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

"""Single update loop for native policies and joint video-action models."""

import json
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist

from . import checkpoint
from .data.loader import Windows
from .data.transfer import CopyAhead
from .distributed.backend import Backend, local


class WorldTrainer:
    """Accumulate weighted local means before a single global gradient clip and update."""

    def __init__(self, cfg: dict, recipe, backend: Backend):
        self.cfg = cfg
        self.options = cfg["training"]
        self.output = Path(cfg["output_dir"])
        self.recipe = recipe
        self.backend = backend
        loader = cfg.get("loader", {})
        self.windows = Windows(recipe, self.options, backend, loader)
        self.transfer = CopyAhead(backend) if loader.get("async_h2d") else None
        # Keep native names for optimizer groups, checkpoints and policy exports.
        self.model = recipe.model
        self.forward_model = backend.parallelize(self.model)
        self.optimizer = recipe.optimizer(self.model)
        actual = [id(p) for group in self.optimizer.param_groups for p in group["params"]]
        expected = {id(p) for p in self.model.parameters() if p.requires_grad}
        if set(actual) != expected or len(actual) != len(expected) or not actual:
            raise ValueError("Optimizer must cover each trainable parameter exactly once")
        self.step = 0
        self.checks = {}

        # AdamW operates on local storage, keeping optimizer operations outside DTensor dispatch.
        self.shards = []
        if backend.size > 1 and backend.strategy == "fsdp2":
            for group in self.optimizer.param_groups:
                params = []
                for param in group["params"]:
                    view = torch.nn.Parameter(local(param).detach())
                    self.shards.append((param, view))
                    params.append(view)
                group["params"] = params

    def update(self) -> dict:
        """Normalize across all ranks and microbatches, accounting for FSDP gradient averaging."""
        b = self.backend
        b.synchronize()
        start = time.perf_counter()
        self.model.zero_grad(set_to_none=True)
        self.optimizer.zero_grad(set_to_none=True)
        fetch_start = time.perf_counter()
        batches, ids = self.windows.fetch(self.step)
        wait = time.perf_counter() - fetch_start
        stream = self.transfer.batches(batches) if self.transfer else batches
        total = b.reduce(sum(count for _, count in batches))
        if not total:
            raise ValueError("No supervised elements in update")
        metrics = {}
        for i, (inputs, count) in enumerate(stream):
            defer = self.forward_model is not self.model and i + 1 < len(batches)
            # DDP no_sync must cover both the forward and backward of each deferred batch.
            with self.forward_model.no_sync() if defer else nullcontext():
                loss, pieces = self.forward_model(inputs)
                if b.reduce(int(not torch.isfinite(loss))):
                    raise FloatingPointError("Nonfinite training loss")
                for key, value in {**pieces, "loss": loss.detach()}.items():
                    metrics[key] = metrics.get(key, 0.0) + float(value) * count
                b.backward(loss * (count * b.size / total))
        norm = b.clip(self.model, self.options["max_grad_norm"])
        for param, view in self.shards:
            view.data = local(param).detach()
            view.grad = local(param.grad) if param.grad is not None else None
        if not self.checks:
            probes = []
            remaining = {True: 16, False: 8}
            for name, param in self.model.named_parameters():
                if not remaining[param.requires_grad] or (param.requires_grad and param.grad is None):
                    continue
                shard = local(param).detach()
                if shard.numel():
                    probes.append((name, param, shard.flatten()[:128].clone()))
                    remaining[param.requires_grad] -= 1
        schedule = getattr(self.recipe, "learning_rate", None)
        if schedule is not None:
            # The completed update count is restored by checkpoint.load.
            lr = schedule(self.step)
            for group in self.optimizer.param_groups:
                group["lr"] = lr
        self.optimizer.step()
        if not self.checks:
            changed = [name for name, param, before in probes
                       if param.requires_grad and not torch.equal(before, local(param).detach().flatten()[:before.numel()])]
            frozen = [torch.equal(before, local(param).detach().flatten()[:before.numel()])
                      for _, param, before in probes if not param.requires_grad]
            self.checks = dict(first_update=self.step + 1, updated_probe=changed[0] if changed else None,
                               frozen_probes=len(frozen), frozen_unchanged=all(frozen) if frozen else None)
            if not all(frozen):
                raise RuntimeError("A frozen parameter changed")
        self.step += 1
        b.synchronize()
        duration = time.perf_counter() - start
        row = {k: b.reduce(v) / total for k, v in metrics.items()}
        if schedule is not None:
            row["lr"] = lr
        row.update(step=self.step, grad_norm=norm, window_ids=sum(b.gather(ids), []),
                   step_time_ms=b.reduce(duration, dist.ReduceOp.MAX) * 1000,
                   data_wait_ms=b.reduce(wait, dist.ReduceOp.MAX) * 1000,
                   **{self.recipe.count_name: int(total)})
        # Host timings include blocking work but do not force extra device synchronizations.
        details = b.gather((self.windows.sources, self.windows.read_seconds, self.windows.prepare_seconds,
                            self.transfer.nbytes if self.transfer else 0, self.windows.encoder_timings))
        sources = sum((detail[0] for detail in details), [])
        if b.size > 1:
            row["data_by_rank"] = [
                dict(rank=rank, dataset_read_host_ms=read * 1000, batch_prepare_host_ms=prepare * 1000, **timings,
                     **({"async_h2d_bytes": nbytes} if self.transfer else {}))
                for rank, (_, read, prepare, nbytes, timings) in enumerate(details)
            ]
        for key in self.windows.encoder_timings:
            row[key] = max(detail[4][key] for detail in details)
        row["dataset_read_host_ms"] = max(detail[1] for detail in details) * 1000
        row["batch_prepare_host_ms"] = max(detail[2] for detail in details) * 1000
        if self.transfer:
            row["async_h2d_bytes"] = sum(entry[3] for entry in details)
        if sources:
            row["source_windows"] = sources
        if b.api:
            row["peak_memory_mib"] = b.reduce(b.api.max_memory_allocated() / 2**20, dist.ReduceOp.MAX)
        return row

    def fit(self, resume: Path | None = None) -> None:
        """Train until the absolute target step, preserving complete update boundaries."""
        if resume:
            self.step = checkpoint.restore(resume, self.cfg, self.backend, self.model, self.optimizer)
            if self.step >= self.options["steps"]:
                raise ValueError("training.steps must exceed the restored step")
        try:
            while self.step < self.options["steps"]:
                row = self.update()
                if self.backend.rank == 0:
                    line = json.dumps(row, allow_nan=False)
                    with (self.output / "metrics.jsonl").open("a", encoding="utf-8") as log:
                        print(line, file=log)
                    print(line, flush=True)
                interval = self.options["save_every"]
                if interval and self.step % interval == 0:
                    checkpoint.save(self.output / f"step-{self.step}", self.cfg, self.backend,
                                    self.model, self.optimizer, self.step)
        finally:
            self.windows.close()
