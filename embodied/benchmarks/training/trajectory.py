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

"""Observe matched, independent, single-device Spatial training trajectories."""

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import torch

from .capture import fingerprint
from .native_trace import Trace
from .policy_convergence import _split, _write


def spatial_order(plan: dict, output: Path, dataset) -> list[int]:
    """Map the same seeded Spatial positions into each framework's own training reader."""
    import pyarrow.parquet as pq

    wam = plan["model"] in ("openwam_alpha", "cosmos3_edge")
    data = "OpenWAM-LIBERO" if wam else "LIBERO_LeRobot_v3/libero_spatial"
    path = Path(os.environ["ASSET_ROOT"]) / "data" / data
    spans = pq.read_table(path / "meta/episodes", columns=[
        "episode_index", "dataset_from_index", "dataset_to_index"]).to_pylist()
    total = max(x["dataset_to_index"] for x in spans)
    train, held = _split(path, total)
    steps = plan["measurement"]["updates"] + plan["measurement"]["warmup"]
    if len(train) < steps:
        raise ValueError("Not enough distinct Spatial positions")
    generator = torch.Generator().manual_seed(plan["seed"])
    indices = [train[i] for i in torch.randperm(len(train), generator=generator)[:steps].tolist()]
    locations = sorted((x, i) for i, x in enumerate(indices))
    windows = [None] * steps
    cursor = 0
    for span in sorted(spans, key=lambda x: x["dataset_from_index"]):
        while cursor < steps and locations[cursor][0] < span["dataset_to_index"]:
            frame, i = locations[cursor]
            windows[i] = dict(episode=span["episode_index"], frame=frame - span["dataset_from_index"])
            cursor += 1
    _write(output / "schedule.json", dict(held=held, indices=indices, windows=windows))
    if wam and hasattr(dataset, "_cum_n_starts"):
        offsets = {int(ep): i for i, ep in enumerate(dataset._eps_df["episode_index"])}
        indices = []
        for row in windows:
            pos = offsets[row["episode"]]
            start, end = map(int, dataset._cum_n_starts[pos:pos + 2])
            if dataset._window_stride != 1 or start + row["frame"] >= end:
                raise ValueError(f"Unavailable OpenWAM training window {row}")
            indices.append(start + row["frame"])
    elif len(dataset) != total:
        raise ValueError(f"Dataset length {len(dataset)} differs from manifest {total}")
    return indices


def _digest(tensor):
    value = tensor.detach().cpu().contiguous()
    if value.is_floating_point() and not torch.isfinite(value).all():
        raise FloatingPointError("Nonfinite state")
    return hashlib.sha256(value.reshape(-1).view(torch.uint8).numpy()).hexdigest()


def state_digests(parameters: dict) -> dict:
    """Hash each complete parameter on the host, avoiding a second full accelerator copy."""
    result = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        items = sorted(parameters.items())
        for i in range(0, len(items), 12):
            pending = {n: pool.submit(_digest, p.detach().cpu()) for n, p in items[i:i + 12]}
            result.update({n: task.result() for n, task in pending.items()})
    return result


def _probe(tensors, step):
    # Rotate the observed block for each update. Use identical coordinates for all five fields.
    blocks = []
    for tensor in tensors:
        flat = tensor.detach().view(-1)
        count = min(flat.numel(), 32)
        offset = (step * 65537) % (flat.numel() - count + 1)
        blocks.append(flat.narrow(0, offset, count))
    if not blocks:
        raise ValueError("Missing optimizer tensors")
    return torch.cat(blocks).cpu().float()


class Trajectory(Trace):
    """Sample every optimized tensor on every update and compare complete model checkpoints."""

    def __init__(self, plan, output, stack):
        super().__init__(plan, output, stack)
        self.output = output
        self.total = plan["measurement"]["updates"]

    def attach(self, model, optimizer, zero=None, *, objective=None):
        super().attach(model, optimizer, zero, objective=objective)
        if self.model == "fastwam":
            encode = model.encode_prompt

            def record_prompt(prompt, *args, **kwargs):
                # WorldTrainer encodes before forward, while native FastWAM encodes inside it.
                self.inputs["prompt"] = [prompt] if isinstance(prompt, str) else list(prompt)
                return encode(prompt, *args, **kwargs)

            self.stack.enter_context(patch.object(model, "encode_prompt", record_prompt))

    def loader(self, loader):
        super().loader(loader)
        loader.batch_sampler.sampler = spatial_order(self.plan, self.output, loader.dataset)

    def start_state(self):
        if self.steps == 0:
            self.names = sorted(self.trainable)
            self.parameters = [self.trainable[key] for key in self.names]
            self.manifest = {n: (list(p.shape), str(p.dtype)) for n, p in self.trainable.items()}
            self.frozen = {n: p for n, p in self.full_model.named_parameters() if not p.requires_grad}
            if self.model in ("fastwam", "openwam_alpha") and hasattr(self.full_model, "vae_names"):
                # Diffusers stores the same frozen Wan tensors under different module names.
                names = self.full_model.vae_names
                prefix = "vae." if self.model == "fastwam" else "video_backbone.vae."
                remapped = {(prefix + "model." + names[k[len(prefix):]] if k.startswith(prefix) else k): v
                            for k, v in self.frozen.items()}
                if len(remapped) != len(self.frozen):
                    raise ValueError("Duplicate frozen Wan parameter name")
                self.frozen = remapped
            _write(self.output / "initial.json", dict(trainable=self.manifest,
                   values=state_digests(self.trainable), frozen=state_digests(self.frozen)))
            self.schedule = json.loads((self.output / "schedule.json").read_text())["windows"]

    def before_step(self, optimizer, _args, _kwargs):
        if self.zero is not None or self.probes is not None or not self.losses or not self.inputs:
            raise ValueError("Expected one unsharded native optimizer update")
        rates = {}
        for group in optimizer.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    rates[self.params[id(p)]] = float(group["lr"])
        if set(rates) != set(self.names):
            raise ValueError("Changed or missing optimizer parameters")
        grads = [p.grad for p in self.parameters]
        self.norm = float(torch.stack([torch.linalg.vector_norm(g.float()).square() for g in grads]).sum().sqrt())
        self.initial = _probe(self.parameters, self.steps)
        self.probes = dict(lr=fingerprint([rates[k] for k in self.names]), rates=sorted(set(rates.values())),
                           before=fingerprint(self.initial), grad=fingerprint(_probe(grads, self.steps)))

    def finish(self):
        if not self.probes or not self.sources or not self.work or min(self.work.values()) <= 0:
            raise ValueError("Incomplete trajectory update")
        source = self.sources.pop(0)
        if source != self.schedule[self.steps]:
            raise ValueError(f"Unexpected window at step {self.steps + 1}: {source} vs {self.schedule[self.steps]}")
        final = _probe(self.parameters, self.steps)
        states = [self.optimizer.state[p] for p in self.parameters]
        if any(float(state["step"]) != self.steps + 1 for state in states):
            raise ValueError("Unexpected Adam update count")
        for field in ("exp_avg", "exp_avg_sq"):
            self.probes[field] = fingerprint(_probe([state[field] for state in states], self.steps))
        self.probes.update(after=fingerprint(final), delta=fingerprint(final - self.initial))
        self.steps += 1
        row = dict(role=self.role, sources=[source], work={k: int(v) for k, v in self.work.items()},
                   inputs=self.inputs, rng=self.rng, probes=self.probes, parameters=len(self.names),
                   metrics=dict(step=self.steps, grad_norm=self.norm, **self.losses))
        if self.model == "fastwam":
            row["pre_clip_norm"] = getattr(self, "pre_clip_norm", None)
            self.pre_clip_norm = None
        print(json.dumps(row, allow_nan=False), file=self.stream, flush=True)
        self.inputs, self.losses, self.probes = {}, {}, None
        if self.steps in (100, self.total):
            checkpoint = dict(values=state_digests(self.trainable), frozen=state_digests(self.frozen))
            _write(self.output / f"checkpoint-{self.steps}.json", checkpoint)
        if self.steps == self.total:
            torch.save({n: p.detach().cpu() for n, p in self.trainable.items()}, self.output / "endpoint.pt")
