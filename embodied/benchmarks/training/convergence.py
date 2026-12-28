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

"""Measure GR00T flow loss on fixed, episode-disjoint LIBERO windows under torchrun."""

import argparse
import json
import math
import random
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset

from embodied.checkpoint import export
from embodied.config import check_assets, load_config
from embodied.distributed.backend import init_backend
from embodied.models.registry import get_model
from embodied.train import provenance
from embodied.trainer import WorldTrainer

from .capture import fingerprint
from .curves import trend
from .groot_split import partition


@contextmanager
def isolated_rng(api: object):
    """Do not let validation change subsequent training noise or dropout."""
    states = random.getstate(), np.random.get_state(), torch.get_rng_state(), api.get_rng_state()
    try:
        yield
    finally:
        random.setstate(states[0])
        np.random.set_state(states[1])
        torch.set_rng_state(states[2])
        api.set_rng_state(states[3])


@torch.no_grad()
def evaluate(trainer: WorldTrainer, samples: list, draws: int) -> dict:
    """Compare repeated draws with the same noise, times and windows at every checkpoint."""
    b = trainer.backend
    records = []
    trainer.model.eval()
    try:
        with isolated_rng(b.api):
            for index, inputs, count in samples:
                for draw in range(draws):
                    seed = 100000 + index * draws + draw
                    torch.manual_seed(seed)
                    loss, _ = trainer.model(inputs)
                    value = float(loss)
                    if not math.isfinite(value) or count <= 0:
                        raise ValueError("Invalid evaluation loss or supervision")
                    records.append(dict(index=index, seed=seed, loss=value, count=count))
    finally:
        trainer.model.train()
    rows = sum(b.gather(records), [])
    loss = sum(r["loss"] * r["count"] for r in rows) / sum(r["count"] for r in rows)
    return dict(step=trainer.step, loss=loss, observations=rows)


def controller_target(action: torch.Tensor) -> torch.Tensor:
    """Convert the Spatial dataset's binary open flag into the LIBERO controller command."""
    if action.shape != (7,) or action[-1].item() not in (0, 1):
        raise ValueError("Expected a seven-coordinate action with a binary gripper open flag")
    target = action.float().cpu().clone()
    target[-1] = 1 - 2 * target[-1]
    return target


def check_supervision(item: dict, inputs: dict, count: int, stats: dict, *, chunk_size: int = 40) -> None:
    """Reconstruct the complete LIBERO mask independently from raw padding flags."""
    padding = item["action_is_pad"].bool()
    action = item["action"]
    mask = inputs["action_mask"]
    if (not 1 <= chunk_size <= 40 or action.shape != (chunk_size, 7) or padding.shape != (chunk_size,)
            or mask.shape != (1, 40, 132) or inputs["action"].shape != mask.shape):
        raise ValueError("Unexpected LIBERO action shape")
    expected = torch.zeros_like(mask)
    expected[0, :chunk_size, :7] = (~padding).unsqueeze(1)
    if not torch.equal(expected, mask) or int(expected.sum()) != count:
        raise ValueError("Incorrect action mask or valid coordinate count")
    if not torch.isfinite(inputs["action"]).all() or torch.any(inputs["action"][mask == 0] != 0):
        raise ValueError("Invalid normalized or padded actions")
    low, high = (torch.as_tensor(stats[k], dtype=action.dtype) for k in ("min", "max"))
    if low.shape != (7,) or high.shape != (7,) or not torch.all(high > low):
        raise ValueError("Expected seven nonconstant LIBERO action ranges")
    target = (2 * (action - low) / (high - low) - 1).clamp(-1, 1)
    if not torch.equal(inputs["action"][0, :chunk_size, :7][~padding], target[~padding]):
        raise ValueError("Normalized actions disagree with dataset statistics")
    if int(inputs["embodiment_id"].item()) != 2:
        raise ValueError("Expected libero_sim embodiment 2")


def run(args: argparse.Namespace) -> None:
    """Run a fixed-work comparison without changing the packaged training recipe."""
    cfg = load_config("groot_n17", [f"training.steps={args.steps}", f"training.accumulation={args.accumulation}",
                                    f"training.shuffle={str(args.mode == 'shuffle').lower()}",
                                    f"distributed.backend={args.backend}", f"distributed.strategy={args.strategy}"])
    check_assets(cfg)
    with init_backend(cfg["distributed"]) as b:
        batch = b.size * args.accumulation * cfg["training"]["micro_batch"]
        if args.mode in ("fixed", "fixed_noise") and batch != 4:
            raise ValueError("Fixed-window experiments require global batch 4")
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        recipe = get_model(cfg["model"])(cfg, b.device)
        dataset = recipe.dataset
        train, held = partition(dataset.meta.episodes, len(dataset))
        if len(held) % b.size:
            raise ValueError("Spatial validation windows must split evenly across ranks")
        if args.mode in ("fixed", "fixed_noise", "small"):
            train = train[:32 if args.mode == "small" else 4]
        recipe.dataset = Subset(dataset, train)
        trainer = WorldTrainer(cfg, recipe, b)
        validation, evidence = [], []
        validation_episodes = {episode for _, episode in held}
        for index, episode in held[b.rank::b.size]:
            item = dataset[index]
            if int(item["episode_index"]) != episode:
                raise ValueError("Wrong validation episode")
            # LeRobot gates training crops and state dropout on gradient tracking.
            with torch.no_grad():
                inputs, count = recipe.batch([item])
            check_supervision(item, inputs, count, dataset.meta.stats["action"])
            validation.append((index, inputs, count))
            evidence.append(dict(index=index, episode=episode, inputs=fingerprint(inputs), count=count))
        batch_info = sum(b.gather(evidence), [])
        if not b.rank:
            args.output.mkdir(parents=True)
            spec = dict(config=cfg, mode=args.mode, draws=args.draws, interval=args.interval,
                        train_windows=len(train), held_out=batch_info, provenance=provenance(cfg),
                        validation_augmentation=False, seed=42, world_size=b.size)
            (args.output / "spec.json").write_text(json.dumps(spec, indent=2))
        torch.manual_seed(42 + b.rank)
        losses = []
        metrics = [evaluate(trainer, validation, args.draws)]
        if not b.rank:
            print("validation", 0, metrics[0]["loss"], flush=True)
        for step in range(1, args.steps + 1):
            if args.mode == "fixed_noise":
                random.seed(42 + b.rank)
                np.random.seed(42 + b.rank)
                torch.manual_seed(42 + b.rank)
            row = trainer.update()
            if len(row.get("source_windows", [])) != batch or any(
                    source["episode"] in validation_episodes for source in row["source_windows"]):
                raise ValueError("Missing training sources or overlap with held-out episodes")
            if not b.rank:
                losses.append(row["loss"])
                with (args.output / "training.jsonl").open("a") as stream:
                    print(json.dumps(row, allow_nan=False), file=stream)
            if step in args.export_steps:
                dest = args.output / f"step-{step}"
                if not b.rank:
                    dest.mkdir()
                with isolated_rng(b.api):
                    export(recipe, b, trainer.model, dest, step)
            if step % args.interval == 0 or step == args.steps or step in args.export_steps:
                metrics.append(evaluate(trainer, validation, args.draws))
                if not b.rank:
                    print("validation", step, metrics[-1]["loss"], flush=True)
                    report = dict(training=trend(losses), validation=metrics, quality_verified=False,
                                  status="completed" if step == args.steps else "running",
                                  validation_change=metrics[-1]["loss"] - metrics[0]["loss"])
                    (args.output / "loss.json").write_text(json.dumps(report, allow_nan=False, indent=2))


def main() -> None:
    """Use independent output directories for each sampling mode."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["torch", "hyper"], default="hyper")
    parser.add_argument("--strategy", choices=["fsdp2", "ddp"], default="fsdp2")
    parser.add_argument("--mode", choices=["fixed", "fixed_noise", "small", "sequential", "shuffle"],
                        default="shuffle")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--accumulation", type=int, default=2)
    parser.add_argument("--export-steps", type=int, nargs="+", default=[])
    parser.add_argument("--interval", type=int, default=100)
    parser.add_argument("--draws", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 2 or args.interval < 2 or args.draws < 1 or args.output.exists():
        parser.error("Require a new directory, positive draws, steps and interval >= 2")
    if args.accumulation < 1 or any(not 1 <= step <= args.steps for step in args.export_steps):
        parser.error("Require positive accumulation and export steps within the run")
    run(args)


if __name__ == "__main__":
    main()
