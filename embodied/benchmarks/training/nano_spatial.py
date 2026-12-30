# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

"""Adapt NVIDIA's LIBERO action-policy recipe to the fixed Spatial holdout."""

import argparse
import copy
import json
import math
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed import checkpoint as dcp

from .adapters.cosmos_npu import initialize
from .convergence import isolated_rng
from .curves import trend
from .policy_convergence import _seed, _write, validate

CONFIG = Path(__file__).with_name("configs") / "nano_spatial.toml"


class SpatialStream(torch.utils.data.IterableDataset):
    """Select complete 16-action windows before packing. Fail on decoding errors instead of resampling."""

    def __init__(self, *, validation=False, offset=0, **kwargs):
        from cosmos_framework.data.generator.action.datasets.action_sft_dataset import get_action_libero_sft_dataset

        kwargs.update(split="full", iterable_shuffle=False)
        self.sft = get_action_libero_sft_dataset(**kwargs)
        data = self.sft._dataset
        by_task = {}
        for i, start in enumerate(data._ep_starts):
            by_task.setdefault(int(data._row_task[start]), []).append(i)
        if len(by_task) != 10 or min(map(len, by_task.values())) < 2:
            raise ValueError("Expected training and holdout demonstrations for ten Spatial instructions")
        held = {items[-1] for items in by_task.values()}
        self.excluded = sorted(int(data._ep_vals[i]) for i in held)
        self.validation = validation
        self.offset = offset
        self.indices = []
        self.rows = {}
        self.emitted = []
        start = 0
        for i, end in enumerate(data._valid_cum.tolist()):
            if validation and i in held:
                length = end - start + data._chunk_length
                for quarter in range(4):
                    offset = quarter * length // 4
                    if start + offset >= end:
                        raise ValueError("Quarter-frame validation window crosses the episode boundary")
                    self.indices.append(start + offset)
                    self.rows[start + offset] = self.describe(start + offset)
            elif not validation and i not in held:
                self.indices.extend(range(start, end))
            start = end

    def describe(self, index):
        data = self.sft._dataset
        episode = int(np.searchsorted(data._valid_cum, index, side="right"))
        frame = index - (int(data._valid_cum[episode - 1]) if episode else 0)
        source = int(data._ep_starts[episode]) + frame
        return dict(index=source, episode=int(data._ep_vals[episode]), frame=frame,
                    task=data._tasks[int(data._row_task[source])])

    def __len__(self):
        return len(self.indices)

    def __iter__(self):
        epoch = 0
        while True:
            if self.validation:
                order = range(len(self))
            else:
                order = torch.randperm(len(self), generator=torch.Generator().manual_seed(42 + epoch)).tolist()
                if not epoch:
                    order = order[self.offset:]
            for position in order[self.shard_rank::self.shard_world_size]:
                index = self.indices[position]
                row = self.describe(index)
                if (row["episode"] in self.excluded) != self.validation:
                    raise ValueError("Invalid training/validation split")
                item = self.sft._dataset._build_item(index)
                sample = self.sft._transform(item, self.sft._resolution)
                self.emitted.append(row)
                yield sample
            epoch += 1


def configure(cfg, validation=False, offset=0):
    """Keep the upstream transform, rank partitioning and packing with a controlled window sampler."""
    from omegaconf import open_dict

    dataset = cfg.dataloader_train.dataloader.datasets.libero.dataset
    with open_dict(dataset):
        dataset._target_ = SpatialStream
        dataset.validation = validation
        dataset.offset = offset


def read_validation(cfg, recipe):
    from cosmos_framework.utils.lazy_config import instantiate

    cfg = copy.deepcopy(cfg)
    configure(cfg, True)
    loader = instantiate(cfg.dataloader_train)
    stream = loader.dataloader_list[0].dataset
    windows = []
    iterator = iter(loader)
    for _ in range(len(stream) // dist.get_world_size()):
        inputs, count = recipe.batch([next(iterator)])
        row, = stream.emitted
        stream.emitted.clear()
        windows.append((row, inputs, count))
    return windows, stream


def validate_nano(trainer, windows, iteration):
    """Pin the upstream deterministic diffusion time, which depends on iteration and rank."""
    with patch.object(trainer.model, "iteration", iteration), patch.object(
            trainer.model.executor, "_record_optimizer_window_modality_activity", return_value=None):
        return validate(trainer, copy.deepcopy(windows), 1)


def training_update(trainer, flow, terminal_probability):
    """Restore the structured OmegaConf field by assignment, including after an interrupted update."""
    previous = flow.video_terminal_noise_prob
    try:
        flow.video_terminal_noise_prob = terminal_probability
        return trainer.update()
    finally:
        flow.video_terminal_noise_prob = previous


def nano_history(root):
    """Verify each stage back to the base and recover its cumulative sampler offset."""
    from .policy_report import audit_curve

    seen, positions = set(), set()
    latest, panel, first, offset = None, None, None, 0
    while root:
        path = Path(root).resolve()
        if path in seen:
            raise ValueError("Circular Nano warm-start history")
        seen.add(path)
        stage = audit_curve(path, nano_stage=True)
        spec = json.loads((path / "spec.json").read_text())
        if not latest:
            latest, panel = stage, spec["held_out"]
        elif (spec["held_out"] != panel or offset != spec.get("sample_offset", 0) + stage["steps"] * 4
              or not all(math.isclose(first[k], stage["validation"][-1][k], rel_tol=1e-6, abs_tol=1e-7)
                         for k in ("loss", "loss_action", "loss_video"))):
            raise ValueError("Inconsistent Nano stage boundary")
        indices = {w["index"] for line in (path / "training.jsonl").read_text().splitlines()
                   for w in json.loads(line)["source_windows"]}
        if len(indices) != stage["steps"] * 4 or positions.intersection(indices):
            raise ValueError("Repeated Nano training positions")
        positions.update(indices)
        first, offset = stage["validation"][0], spec.get("sample_offset", 0)
        root = spec.get("warm_start")
    if latest is None or offset:
        raise ValueError("Incomplete Nano warm-start history")
    return latest, positions


def train(root, steps, warm_start=None, export_steps=(), terminal_probability=0.0):
    """Start from NVIDIA's base or a complete Spatial endpoint with a fresh optimizer."""
    cfg = initialize(CONFIG)
    from benchmarks.training.adapters.cosmos_droid import CosmosBackend, Recipe
    from embodied.trainer import WorldTrainer

    rank, size = dist.get_rank(), dist.get_world_size()
    if size != 4:
        raise ValueError("Expected four ranks")
    if not rank:
        root.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    _seed(42)
    torch.use_deterministic_algorithms(True)
    prior = set()
    checkpoint = Path(os.environ["BASE_CHECKPOINT_PATH"])
    if warm_start:
        previous, prior = nano_history(warm_start)
        checkpoint = warm_start / f"step-{previous['steps']}" / "export"
    sample_offset = len(prior)
    configure(cfg, offset=sample_offset)
    recipe = Recipe(cfg, steps, checkpoint, trained=bool(warm_start))
    if warm_start:
        recipe.model.iteration = len(prior) // size
    flow = recipe.model.executor.config.rectified_flow_training_config
    if terminal_probability and flow.independent_action_schedule:
        raise ValueError("Terminal sampling requires a shared vision and action schedule")
    validation_iteration = recipe.model.iteration
    source = recipe.dataset.loader.dataloader_list[0].dataset
    settings = dict(steps=steps, micro_batch=1, accumulation=1, shuffle=False, seed=42, max_grad_norm=1.0)
    backend = CosmosBackend(recipe)
    if any(item != recipe.frequencies for item in backend.gather(recipe.frequencies)):
        raise ValueError("Nano frequency buffers disagree across ranks")
    trainer = WorldTrainer(dict(training=settings, output_dir=str(root)), recipe, backend)
    with isolated_rng(backend.api):
        windows, panel = read_validation(cfg, recipe)
    if panel.excluded != source.excluded or len(panel) != 40:
        raise ValueError("Inconsistent holdout")
    if warm_start:
        old = json.loads((warm_start / "spec.json").read_text())
        # Legacy exports sampled with their live iteration. New exports record the fixed one.
        validation_iteration = old.get("validation_iteration", previous["steps"])
        if old["held_out"] != list(panel.rows.values()) or old["train_windows"] != len(source):
            raise ValueError("Warm start requires the same Spatial split")
        if len(prior) + steps * size > len(source):
            raise ValueError("Warm start would repeat training windows")
    if not rank:
        _write(root / "spec.json", dict(model="cosmos3_nano", global_batch=size, steps=steps,
                                         train_windows=len(source), held_out=list(panel.rows.values()),
                                         config=CONFIG.read_text(), dataset=os.environ["LIBERO_ROOT"],
                                         warm_start=str(warm_start.resolve()) if warm_start else None,
                                         sample_offset=len(prior), export_steps=list(export_steps),
                                         terminal_probability=terminal_probability,
                                         frequencies=recipe.frequencies, validation_iteration=validation_iteration))
    losses, checks = [], []
    for step in range(steps + 1):
        if step % 100 == 0 or step == steps or step in export_steps:
            metrics = validate_nano(trainer, windows, validation_iteration)
            if warm_start and not step:
                if not rank:
                    _write(root / "reload.json", metrics)
                for key in ("loss", "loss_video", "loss_action"):
                    if not math.isclose(metrics[key], previous["validation"][-1][key], rel_tol=1e-6, abs_tol=1e-7):
                        raise ValueError(f"Warm-start validation mismatch for {key}: "
                                         f"{metrics[key]} vs {previous['validation'][-1][key]}")
            checks.append(metrics)
            if not rank:
                print("validation", step, metrics["loss"], metrics["loss_action"], flush=True)
                _write(root / "validation.json", checks)
        if step == steps or step in export_steps:
            state = {"net." + key: value for key, value in recipe.model.pipeline.net.state_dict().items()}
            dcp.save(state, checkpoint_id=root / f"step-{step}/export/model")
            if not rank:
                _write(root / f"step-{step}/export/frequencies.json", recipe.frequencies)
            dist.barrier()
        if step == steps:
            break
        _seed(42 + sample_offset + step * size + rank)
        # Only change the training draws. The validation panel keeps the reference noise levels.
        record = training_update(trainer, flow, terminal_probability)
        row, = source.emitted
        source.emitted.clear()
        record["source_windows"] = backend.gather(row)
        indices = {r["index"] for r in record["source_windows"]}
        if len(indices) != size or indices.intersection(prior):
            raise ValueError("Replicated training windows")
        prior.update(indices)
        if not rank:
            losses.append(record["loss"])
            with (root / "training.jsonl").open("a", encoding="utf-8") as log:
                print(json.dumps(record, allow_nan=False), file=log)
            if trainer.step % 25 == 0 or trainer.step <= 3:
                print("train", trainer.step, record["loss"], record["step_time_ms"], flush=True)
    if not rank:
        _write(root / "result.json", dict(steps=steps, checks=trainer.checks, training=trend(losses),
                                          validation=[{k: v for k, v in r.items() if k != "observations"}
                                                      for r in checks]))
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--warm-start", type=Path, help="Previous completed Nano run, including action head")
    parser.add_argument("--terminal-probability", type=float, default=0.0,
                        help="Probability of starting a training example at pure noise on the shared schedule")
    parser.add_argument("--export-steps", type=int, nargs="+", default=[])
    args = parser.parse_args()
    if args.steps < 2 or any(not 0 < step < args.steps for step in args.export_steps):
        parser.error("Invalid update count or intermediate export step")
    if not 0 <= args.terminal_probability <= 1:
        parser.error("Expected a terminal noise probability in [0, 1]")
    train(args.output, args.steps, args.warm_start, args.export_steps, args.terminal_probability)
