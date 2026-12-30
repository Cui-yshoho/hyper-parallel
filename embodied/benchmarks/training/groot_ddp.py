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

"""Reproduce the GR00T Spatial Batch 16 comparison under two independent DDP launches."""

import argparse
import json
import math
import os
import sys
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from unittest.mock import patch

import torch

from .adapters import lerobot
from .evidence import observe_draws
from .groot import ROLES, expected_windows, paired_libero, read, spatial_metadata, validation_summary, write
from .groot_split import partition
from .native_trace import _seed


class MatchedWindows:
    """Seed each sample independently of loader lookahead and forward scheduling."""

    save_policy = True

    def __init__(self, output, steps, rank, stream):
        self.output = output
        self.steps = steps
        self.rank = rank
        self.stream = stream
        self.samples = []
        self.micro = 0
        self.peer_offset = 0
        self.pending = {}

    def prepare(self, dataset, model):
        """Compute action counts from episode boundaries and verify masks during forward."""
        from .groot_worker import parameters

        train, held = partition(dataset.meta.episodes, len(dataset))
        if self.steps * 16 > len(train):
            raise ValueError("This comparison uses a single shuffled epoch")
        order = torch.randperm(len(train), generator=torch.Generator().manual_seed(42))
        self.indices = [train[i] for i in order[:self.steps * 16].tolist()]
        counts = {}
        for row in dataset.meta.episodes:
            end = int(row["dataset_to_index"])
            for index in range(int(row["dataset_from_index"]), end):
                counts[index] = 7 * min(40, end - index)
        self.counts = [counts[i] for i in self.indices]
        if self.rank == 0:
            write(self.output / "plan.json", dict(steps=self.steps, held=held, initial=parameters(model)))
        return train

    def source(self, sample):
        pos = len(self.samples) * 8 + self.rank
        if int(sample["index"]) != self.indices[pos]:
            raise ValueError(f"Unexpected training sample at position {pos}")
        self.samples.append(dict(index=self.indices[pos], episode=int(sample["episode_index"]),
                                 frame=int(sample["frame_index"]), count=self.counts[pos]))
        _seed(42000 + pos)

    def attach(self, model):
        """Observe actual diffusion draws inside the original policy forward."""
        from .groot_worker import signature

        original = model.forward

        @wraps(original)
        def forward(batch, *args, **kwargs):
            row = self.samples[self.micro]
            if int(batch["action_mask"].sum()) != row["count"]:
                raise ValueError("GR00T action mask differs from episode boundaries")
            row["inputs"] = signature({k: v for k, v in batch.items() if k != "logging_id"})
            _seed(142000 + self.micro * 8 + self.rank)
            with ExitStack() as stack:
                row["draws"] = observe_draws(stack, "groot_n17", model)
                loss, pieces = original(batch, *args, **kwargs)
            if not all(row["draws"].values()):
                raise ValueError("Missing diffusion noise or time evidence")
            row["loss"] = float(loss.detach())
            start = (self.micro // 2) * 16
            self.micro += 1
            if self.output.name == "lerobot":
                # Accelerate divides by two and DDP averages eight replicas.
                loss = loss * (16 * row["count"] / sum(self.counts[start:start + 16]))
            return loss, pieces

        model.forward = forward

    def record(self, norm):
        if self.micro % 2 or self.micro != len(self.samples):
            raise ValueError("Update did not cover both microbatches")
        row = dict(step=self.micro // 2, grad_norm=float(norm), micro=self.samples[-2:])
        print(json.dumps(row, allow_nan=False), file=self.stream, flush=True)
        # The slower rank of the two independent jobs checks each shared prefix.
        stop = self.output.parent / "mismatch.txt"
        if stop.exists():
            raise ValueError(stop.read_text(encoding="utf-8"))
        other = ROLES[1] if self.output.name == ROLES[0] else ROLES[0]
        peer = self.output.parent / other / f"rank{self.rank}.jsonl"
        self.pending[row["step"]] = row
        if peer.is_file():
            with peer.open(encoding="utf-8") as stream:
                stream.seek(self.peer_offset)
                while self.pending:
                    line = stream.readline()
                    if not line.endswith("\n"):
                        break
                    step = next(iter(self.pending))
                    if json.loads(line) != self.pending.pop(step):
                        reason = f"DDP discrepancy on rank {self.rank}, step {step}"
                        stop.write_text(reason, encoding="utf-8")
                        raise ValueError(reason)
                    self.peer_offset = stream.tell()


def worldtrainer(trace):
    """Keep WorldTrainer's native weighting, clipping, optimizer and export paths."""
    from embodied.checkpoint import export
    from embodied.config import check_assets, load_config
    from embodied.distributed.backend import init_backend
    from embodied.models.registry import get_model
    from embodied.trainer import WorldTrainer
    from .groot_worker import parameters

    cfg = load_config("groot_n17", ["distributed.backend=torch", "distributed.strategy=ddp",
                                    "training.accumulation=2", "training.shuffle=true",
                                    f"training.steps={trace.steps}"])
    check_assets(cfg)
    with init_backend(cfg["distributed"]) as backend:
        _seed(42)
        recipe = get_model(cfg["model"])(cfg, backend.device)
        train = trace.prepare(recipe.dataset, recipe.model)
        recipe.dataset = torch.utils.data.Subset(recipe.dataset, train)
        prepare = recipe.batch

        def batch(samples):
            trace.source(samples[0])
            return prepare(samples)

        recipe.batch = batch
        trainer = WorldTrainer(cfg, recipe, backend)
        trace.attach(trainer.model)
        for _ in range(trace.steps):
            trace.record(trainer.update()["grad_norm"])
        if not trace.save_policy:
            return
        if not trace.rank:
            write(trace.output / "endpoint.json", parameters(trainer.model))
        export(recipe, backend, trainer.model, trace.output, trainer.step)


def reference(trace, native, argv):
    """Use LeRobot's trainer with CPU normalization, prescribed samples and a fixed LR."""
    from accelerate import Accelerator
    from .groot_worker import parameters

    prepare, cycle, update = Accelerator.prepare, native.cycle, native.update_policy
    make = native.make_pre_post_processors
    processors = []

    def pipeline(*args, **kwargs):
        pair = make(*args, **kwargs)
        processors.extend(pair)
        return pair

    def prepare_ddp(acc, *args, **kwargs):
        if len(args) >= 3 and isinstance(args[1], torch.optim.Optimizer):
            if acc.num_processes != 8 or acc.gradient_accumulation_steps != 2 or acc.device.type != "npu":
                raise ValueError("Expected eight NPU replicas and two microbatches")
            model, _, loader = args[:3]
            trace.prepare(loader.dataset, model)
            loader.batch_sampler.sampler = trace.indices
            kwargs["device_placement"] = [None, None, False] + [None] * (len(args) - 3)
            trace.attach(model)
        return prepare(acc, *args, **kwargs)

    def batches(loader):
        for batch in cycle(loader):
            trace.source(batch)
            yield batch

    def step(metrics, policy, batch, optimizer, limit, **kwargs):
        if limit != 1:
            raise ValueError("Unexpected clipping threshold")
        for group in optimizer.param_groups:
            group["lr"] = 1e-4
        kwargs["lr_scheduler"] = None
        result = update(metrics, policy, batch, optimizer, limit, **kwargs)
        acc = kwargs["accelerator"]
        if acc.sync_gradients != (trace.micro % 2 == 0) or acc.optimizer_step_was_skipped:
            raise ValueError("Inconsistent optimizer boundary")
        if acc.sync_gradients:
            trace.record(result[0].grad_norm.val)
            if trace.save_policy and trace.micro == 2 * trace.steps:
                if not trace.rank:
                    model = acc.unwrap_model(policy)
                    write(trace.output / "endpoint.json", parameters(model))
                    model.save_pretrained(trace.output / "export")
                    pre, post = processors
                    for processor in (pre, post):
                        processor.save_pretrained(trace.output / "export")
                acc.wait_for_everyone()
        return result

    with patch.object(sys, "argv", argv), patch.object(Accelerator, "prepare", prepare_ddp), patch.multiple(
            native, cycle=batches, update_policy=step, make_pre_post_processors=pipeline):
        native.main()


def train(root, role, steps, trace_type=MatchedWindows):
    """Launch each role separately using torchrun."""
    from accelerate.utils import set_seed

    if int(os.environ.get("WORLD_SIZE", 1)) != 8:
        raise ValueError("Use torchrun with eight local processes")
    rank = int(os.environ["RANK"])
    torch.npu.set_device(rank)
    set_seed(42)
    out = root / role
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"rank{rank}.jsonl").open("x", encoding="utf-8") as stream:
        trace = trace_type(out, steps, rank, stream)
        if role == "worldtrainer":
            worldtrainer(trace)
        else:
            plan = dict(model="groot_n17", seed=42, hardware=dict(device="npu"), batch=dict(micro=1),
                        measurement=dict(warmup=0, updates=2 * steps))
            argv = lerobot.arguments(plan, out) + ["--accelerator.init_process_group.backend=hccl",
                    "--accelerator.gradient_accumulation.steps=2", "--accelerator.ddp.gradient_as_bucket_view=true"]
            with lerobot.native_runtime(plan) as native:
                reference(trace, native, argv)
        if trace.micro != 2 * steps:
            raise ValueError("Incomplete training run")
    if not rank:
        write(out / "done.json", dict(steps=steps))


def verify(root):
    """Require independent matching updates and an exact full-parameter endpoint before rollout."""
    paths = [root / role for role in ROLES]
    if (paths[0] / "export/model.safetensors").samefile(paths[1] / "export/model.safetensors"):
        raise ValueError("Expected independent runs")
    plans = [read(p / "plan.json") for p in paths]
    plan = plans[0]
    if plan != plans[1] or not plan["initial"] or len(plan["held"]) != 40 or plan["steps"] < 1:
        raise ValueError("Initial parameters, training length or held-out split differ")
    held = {episode for _, episode in plan["held"]}
    reserved = {index for index, _ in plan["held"]}
    if len(held) != 10 or len(reserved) != 40:
        raise ValueError("Expected 40 distinct windows from ten held-out demonstrations")
    if any(read(p / "done.json")["steps"] != plan["steps"] for p in paths):
        raise ValueError("Incomplete training")
    planned_held, windows = expected_windows(spatial_metadata(), plan["steps"] * 16, 42)
    if planned_held != plan["held"]:
        raise ValueError("DDP holdout differs from the Spatial plan")
    seen = reserved.copy()
    for rank in range(8):
        name = f"rank{rank}.jsonl"
        with (paths[0] / name).open(encoding="utf-8") as left, (paths[1] / name).open(encoding="utf-8") as right:
            for step in range(1, plan["steps"] + 1):
                a, b = json.loads(left.readline()), json.loads(right.readline())
                if a != b or a["step"] != step or len(a["micro"]) != 2 or not math.isfinite(a["grad_norm"]):
                    raise ValueError(f"Update differs at rank {rank}, step {step}")
                for micro, row in enumerate(a["micro"]):
                    position = (step - 1) * 16 + micro * 8 + rank
                    if (row["index"], row["episode"], row["frame"], row["count"]) != windows[position]:
                        raise ValueError(f"Unexpected DDP window at position {position}")
                    if (row["index"] in seen or row["episode"] in held or row["count"] <= 0
                            or not row["inputs"] or not math.isfinite(row["loss"])
                            or not all(row["draws"].get(key) for key in ("noise", "time"))):
                        raise ValueError(f"Invalid evidence at rank {rank}, step {step}")
                    seen.add(row["index"])
            if left.readline() or right.readline():
                raise ValueError("Unexpected extra updates")
    a, b = [read(p / "endpoint.json") for p in paths]
    if a != b or a.keys() != plan["initial"].keys() or a == plan["initial"]:
        raise ValueError("Different or unchanged training endpoints")
    return plan, a


def evaluate(root, output, tasks, episodes):
    """Reload each export independently. No actions or observations pass between policies."""
    from accelerate.utils import set_seed
    from .groot_worker import load_export, parameters, simulate, validate

    plan, endpoint = verify(root)
    output.mkdir(parents=True)
    device = torch.device("npu:0")
    validations, results = [], []
    for role in ROLES:
        set_seed(42)
        path = root / role / "export"
        policy = load_export(role, path, 16)
        horizon = policy.chunk_inference_spec().execution_steps if role == "lerobot" else policy.horizon
        if horizon != 16 or parameters(policy) != endpoint:
            raise ValueError(f"{role}: export differs from training endpoint")
        policy.to(device)
        validations.append(validate(policy, path, device, plan["held"], dict(draws=2)))
        results.append(simulate(policy, path, device, dict(tasks=tasks, episodes=episodes), 42))
        write(output / f"{role}.json", dict(validation=validations[-1], libero=results[-1]))
        del policy
    valid = validation_summary(validations, plan["held"], 2)
    paired = paired_libero(results, tasks, episodes, 42, n_action_steps=16)
    overall = paired["overall"]
    overall["outcomes_identical"] = not (overall["only_lerobot"] or overall["only_worldtrainer"])
    overall["both_observed_success"] = min(overall["lerobot_successes"], overall["worldtrainer_successes"]) > 0
    write(output / "comparison.json", dict(validation=valid, libero=paired))
    if validations[0] != validations[1] or not overall["outcomes_identical"]:
        raise ValueError("Reloaded evaluation differs, see comparison.json")
    print(json.dumps(overall))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=[*ROLES, "verify", "evaluate"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1500, help="Optimizer updates per training run")
    parser.add_argument("--output", type=Path, help="New evaluation directory")
    parser.add_argument("--tasks", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--episodes", type=int, default=10)
    args = parser.parse_args()
    if (args.steps < 1 or args.episodes < 1 or len(set(args.tasks)) != len(args.tasks)
            or not set(args.tasks) <= set(range(10))):
        parser.error("Expected positive steps and episodes and unique tasks 0..9")
    root = args.root.resolve()
    if args.phase in ROLES:
        train(root, args.phase, args.steps)
    elif args.phase == "verify":
        plan, endpoint = verify(root)
        print(json.dumps(dict(matched_updates=plan["steps"], matched_parameters=len(endpoint))))
    elif not args.output:
        parser.error("Evaluation requires --output")
    else:
        evaluate(root, args.output, args.tasks, args.episodes)


if __name__ == "__main__":
    main()
