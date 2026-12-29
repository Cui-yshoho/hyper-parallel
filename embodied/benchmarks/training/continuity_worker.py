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

"""Untimed, rank-local evidence for gradient reduction, accumulation and restart."""

import json
import random
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist

from embodied import checkpoint
from embodied.config import check_assets, load_config
from embodied.data.loader import Windows
from embodied.distributed.backend import Backend, init_backend, local
from embodied.models.registry import get_model
from embodied.train import provenance
from embodied.trainer import WorldTrainer

from .capture import fingerprint
from .evidence import digest
from .gradient import check_gradients, reference_shard


def write(path: Path, item: dict) -> None:
    """Reject invalid scalar evidence before publishing a rank record."""
    path.write_text(json.dumps(item, allow_nan=False, indent=2), encoding="utf-8")


def rng(backend: Backend) -> list:
    """Capture every RNG stream restored by the training checkpoint."""
    # Hash the Python generator as one stream instead of storing hundreds of per-word digests.
    return fingerprint([torch.get_rng_state(), backend.api.get_rng_state() if backend.api else None,
                        json.dumps(random.getstate(), allow_nan=False), np.random.get_state()])


def reference(recipe: object, backend: Backend, plan: dict, folder: Path) -> dict:
    """Differentiate each microbatch in isolation and explicitly sum replica gradients."""
    batch = plan["batch"]
    micro = batch["micro"]
    # The gradient reference reads synchronously, with the same logical transform seeds.
    settings = dict(micro_batch=micro, accumulation=batch["accumulation"], seed=plan["seed"], shuffle=False)
    batches, indices = Windows(recipe, settings, backend).fetch(0)
    expected = [((i * backend.size + backend.rank) * micro + j) % len(recipe.dataset)
                for i in range(batch["accumulation"]) for j in range(micro)]
    if indices != expected:
        raise ValueError("Unexpected reference microbatch order")
    counts = backend.gather([int(n) for _, n in batches])
    total = sum(map(sum, counts))
    if total <= 0:
        raise ValueError("Empty global supervision")
    params = dict(recipe.model.named_parameters())
    running = {}
    records = []
    for i, (inputs, count) in enumerate(batches):
        recipe.model.zero_grad(set_to_none=True)
        row = dict(inputs=fingerprint(inputs), rng=rng(backend), count=int(count))
        loss, _ = recipe.model(inputs)
        # Average across ranks only after backward, matching the scale at which low precision runs.
        (loss * (int(count) / (total / backend.size))).backward()
        active = [name for name, p in params.items() if p.grad is not None]
        all_active = backend.gather(active)
        if not active or any(names != active for names in all_active):
            raise ValueError("Reference needs a consistent, nonempty set of active parameters")
        for name in active:
            grad = params[name].grad.detach().contiguous()
            if backend.size > 1:
                dist.all_reduce(grad, op=dist.ReduceOp.SUM)
                grad.div_(backend.size)
            chunk = reference_shard(grad, backend.rank, backend.size)
            if name in running:
                running[name].add_(chunk)
            else:
                running[name] = chunk
        torch.save(running, folder / f"grad-{backend.rank}-{i}.pt")
        records.append(row)
    return dict(batches=records, counts=counts, size=len(recipe.dataset))


def state(trainer: WorldTrainer) -> dict:
    """Include all shards, Adam moments, counters and the RNG streams used by the recipes."""
    views = {id(param): view for param, view in trainer.shards}
    moments = {}
    for name, param in trainer.model.named_parameters():
        values = trainer.optimizer.state.get(views.get(id(param), param))
        if values:
            if float(values["step"]) != trainer.step:
                raise ValueError(f"Wrong optimizer step for {name}")
            moments[name] = [digest(values[key]) for key in ("exp_avg", "exp_avg_sq")]
    if not moments:
        raise ValueError("No active Adam state")
    return dict(step=trainer.step, model={k: digest(v) for k, v in trainer.model.state_dict().items()},
                moments=moments, rng=rng(trainer.backend),
                groups=[{k: v for k, v in g.items() if k != "params"} for g in trainer.optimizer.param_groups])


def train(trainer: WorldTrainer, spec: dict, folder: Path, scratch: Path, resume: bool) -> dict:
    """Observe real updates, including the state immediately after save or restore."""
    b = trainer.backend
    split = spec["split"]
    boundary = scratch / b.name / f"step-{split}"
    if resume:
        trainer.step = checkpoint.restore(boundary, trainer.cfg, b, trainer.model, trainer.optimizer)
        if trainer.step != split:
            raise ValueError("Unexpected resume position")
    checks = []
    batches = []
    method = trainer.windows.prepare_method
    native_batch, backward = getattr(trainer.recipe, method), b.backward

    def batch(samples):
        inputs, count = native_batch(samples)
        batches.append(dict(inputs=fingerprint(inputs), count=int(count)))
        return inputs, count

    def observe_rng(module, args):
        batches[observe_rng.index]["rng"] = rng(b)
        observe_rng.index += 1

    def observe_backward(loss):
        backward(loss)
        if trainer.step == 0:
            if b.size > 1:
                b.impl.finish_backward()
            b.synchronize()
            expected = torch.load(scratch / f"grad-{b.rank}-{len(checks)}.pt",
                                  map_location="cpu", weights_only=True, mmap=True)
            actual = {k: local(p.grad) for k, p in trainer.model.named_parameters() if p.grad is not None}
            checks.append(check_gradients(expected, actual, spec["grad_atol"], spec["grad_rtol"]))

    start = state(trainer) if resume else None
    with (folder / f"curve-{b.rank}.jsonl").open("x") as log, patch.object(trainer.recipe, method, batch), \
            patch.object(b, "backward", observe_backward), trainer.model.register_forward_pre_hook(observe_rng):
        while trainer.step < spec["steps"]:
            batches.clear()
            observe_rng.index = 0
            row = trainer.update()
            metrics = {k: v for k, v in row.items() if not k.endswith("_ms") and k != "peak_memory_mib"}
            print(json.dumps(dict(metrics=metrics, batches=batches), allow_nan=False), file=log, flush=True)
            if trainer.step == split:
                checkpoint.save(boundary, trainer.cfg, b, trainer.model, trainer.optimizer, trainer.step)
                start = state(trainer)
    return dict(checks=checks, boundary=start, final=state(trainer), count_name=trainer.recipe.count_name,
                size=len(trainer.recipe.dataset))


def main() -> None:
    """Initialize independent replicas or the selected trainer from the same seed."""
    spec_file, stage, folder = sys.argv[1:]
    spec = json.loads(Path(spec_file).read_text())
    plan, scratch = spec["plan"], Path(spec["scratch"])
    backend = "torch" if stage == "reference" else stage.split("-")[0]
    seed = plan["seed"]
    cfg = load_config(plan["model"], [f"training.seed={seed}", f"training.steps={spec['steps']}",
                                      "training.save_every=0", "training.export=false", "training.shuffle=false",
                                      f"training.micro_batch={plan['batch']['micro']}",
                                      f"training.accumulation={plan['batch']['accumulation']}",
                                      f"distributed.backend={backend}",
                                      f"distributed.device={plan['hardware']['device']}"])
    if stage != "reference" and "resident_encoders" in plan:
        cfg["resident_encoders"] = plan["resident_encoders"]
    if stage != "reference" and "loader" in plan:
        cfg["loader"].update(plan["loader"])
    check_assets(cfg)
    with init_backend(cfg["distributed"]) as b:
        if b.size != plan["hardware"]["devices"]:
            raise ValueError("Incorrect replica count")
        torch.use_deterministic_algorithms(spec.get("deterministic", False))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        recipe = get_model(cfg["model"])(cfg, b.device)
        trainer = None if stage == "reference" else WorldTrainer(cfg, recipe, b)
        torch.manual_seed(seed + b.rank)
        if trainer is None:
            result = reference(recipe, b, plan, scratch)
        else:
            result = train(trainer, spec, Path(folder), scratch, stage.endswith("-resume"))
        if spec.get("deterministic") and not torch.are_deterministic_algorithms_enabled():
            raise RuntimeError("Deterministic algorithms disabled during training")
        write(Path(folder) / f"rank-{b.rank}.json", dict(stage=stage, rank=b.rank, config=cfg,
                                                        provenance=provenance(cfg), **result))


if __name__ == "__main__":
    main()
