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

"""Diagnostic-only observation of WorldTrainer inputs and local optimizer shards."""

import hashlib
from contextlib import ExitStack
import json
from collections.abc import Mapping
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from .evidence import digest


def local(tensor):
    """Keep trace helpers importable in an upstream-only Python environment."""
    return tensor.to_local() if hasattr(tensor, "to_local") else tensor


def fingerprint(value):
    """Hash each leaf separately so the first mismatched input can be named."""
    if isinstance(value, torch.Tensor):
        cpu = value.detach().cpu().contiguous()
        if cpu.is_floating_point() and not torch.isfinite(cpu).all():
            raise FloatingPointError("Nonfinite training input")
        raw = cpu.reshape(-1).view(torch.uint8).numpy()
        return dict(shape=list(cpu.shape), dtype=str(cpu.dtype), sha256=hashlib.sha256(raw).hexdigest())
    if isinstance(value, np.ndarray):
        return fingerprint(torch.as_tensor(value))
    if isinstance(value, Mapping):
        return {str(k): fingerprint(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [fingerprint(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (str, float, int, bool)) or value is None:
        return hashlib.sha256(json.dumps(value, allow_nan=False).encode()).hexdigest()
    raise TypeError(f"Cannot fingerprint input of type {type(value).__name__}")


def _sample(tensor):
    # Slice before transferring. Never materialize a global DTensor or float-cast a whole shard.
    flat = local(tensor).detach().reshape(-1)
    if flat.numel() <= 1024:
        return flat.to(device="cpu", dtype=torch.float32, copy=True).contiguous()
    stride = max(1, flat.numel() // 16)
    return flat[::stride][:16].to(device="cpu", dtype=torch.float32, copy=True).contiguous()


def _groups(trainer):
    views = {id(param): view for param, view in trainer.shards}
    names = {id(views.get(id(p), p)): n for n, p in trainer.model.named_parameters() if p.requires_grad}
    return [dict(names=[names[id(p)] for p in group["params"]],
                 options={k: v for k, v in group.items() if k != "params"})
            for group in trainer.optimizer.param_groups]


def _update(trainer):
    params = dict(trainer.model.named_parameters())
    before = {key: _sample(param) for key, param in params.items()}
    hashes = {key: {"before": digest(p)} for key, p in params.items()}
    batches = []
    method = trainer.windows.prepare_method
    native_batch = getattr(trainer.recipe, method)

    def observe(samples):
        raw = fingerprint(samples)
        inputs, count = native_batch(samples)
        batches.append(dict(raw=raw, inputs=fingerprint(inputs), count=int(count)))
        return inputs, count

    rng = []

    def record_rng(_module, _args):
        api = trainer.backend.api
        rng.append(dict(cpu=fingerprint(torch.get_rng_state()),
                        device=fingerprint(api.get_rng_state()) if api else None))

    # LeRobot clears gradients inside update_policy, so sample both sides before optimizer.step.
    gradients = {}

    def before_step(_optimizer, _args, _kwargs):
        views = {id(param): view for param, view in trainer.shards}
        for key, param in params.items():
            view = views.get(id(param), param)
            if view.grad is not None:
                hashes[key]["grad"] = digest(view.grad)
                gradients[key] = _sample(view.grad).tolist()

    with ExitStack() as stack:
        target = getattr(trainer, "forward_target", trainer.model)
        if target is None:
            stack.enter_context(patch.object(trainer, "observe_rng", record_rng))
        else:
            stack.enter_context(target.register_forward_pre_hook(record_rng))
        stack.enter_context(trainer.optimizer.register_step_pre_hook(before_step))
        stack.enter_context(patch.object(trainer.recipe, method, observe))
        row = trainer.update()
    views = {id(param): view for param, view in trainer.shards}
    probes = {}
    frozen = {}
    for key, param in params.items():
        prior = before[key]
        after = _sample(param)
        hashes[key]["after"] = digest(param)
        if not param.requires_grad:
            if hashes[key]["before"] != hashes[key]["after"]:
                raise ValueError(f"Frozen parameter changed: {key}")
            frozen[key] = hashes[key]["after"]
            continue
        view = views.get(id(param), param)
        state = trainer.optimizer.state.get(view, {})
        hashes[key]["moments"] = {k: digest(state[k]) for k in ("exp_avg", "exp_avg_sq") if k in state}
        probes[key] = dict(full=hashes[key], shape=list(local(param).shape), dtype=str(param.dtype), initial=prior.tolist(),
                           grad=gradients.get(key),
                           delta=(after - prior).tolist(),
                           moments={k: _sample(state[k]).tolist() for k in ("exp_avg", "exp_avg_sq") if k in state})
    metrics = {key: value for key, value in row.items()
               if not key.endswith("_ms") and key != "peak_memory_mib"}
    return dict(batches=batches, rng=rng, metrics=metrics, frozen=frozen, probes=probes)


def capture(trainer, steps: int, output: Path) -> dict:
    """Run untimed updates. Record exact input fingerprints and bounded parameter samples."""
    rank = trainer.backend.rank
    groups = _groups(trainer)
    with (output / f"trace-{rank}.jsonl").open("x", encoding="utf-8") as stream:
        for _ in range(steps):
            print(json.dumps(_update(trainer), allow_nan=False), file=stream, flush=True)
    return dict(rank=rank, optimizer=type(trainer.optimizer).__name__, groups=groups,
                count_name=trainer.recipe.count_name)
