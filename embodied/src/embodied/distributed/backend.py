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

"""One process per device, with replicated or root-sharded parameters."""

import os
from contextlib import contextmanager
from importlib import import_module

import torch
import torch.distributed as dist


def local(tensor: torch.Tensor) -> torch.Tensor:
    """Access the local shard without gathering parameters."""
    return tensor.to_local() if hasattr(tensor, "to_local") else tensor


class Backend:
    """Coordinate a single data-parallel group."""

    def __init__(self, cfg: dict):
        self.rank = int(os.getenv("RANK", "0"))
        self.size = int(os.getenv("WORLD_SIZE", "1"))
        self.kind = cfg["device"]
        self.name = cfg["backend"]
        self.strategy = cfg.get("strategy", "fsdp2")
        self.device = torch.device(self.kind)
        self.api = None
        self.large_npu_group = False
        if self.kind != "cpu":
            self.api = getattr(torch, self.kind)
            self.device = torch.device(self.kind, int(os.getenv("LOCAL_RANK", "0")))
            self.api.set_device(self.device)
        if self.size > 1 and self.kind == "cpu" and self.strategy == "fsdp2":
            raise ValueError("Multi-rank FSDP2 requires npu or cuda")
        self.impl = import_module(f"embodied.distributed.{self.name}")

    def synchronize(self) -> None:
        """Finish pending accelerator operations."""
        if self.api:
            self.api.synchronize()

    def reduce(self, value: float, op=dist.ReduceOp.SUM) -> float:
        """Reduce a scalar across data-parallel ranks."""
        if self.size == 1:
            return value
        tensor = torch.tensor(float(value), device=self.device, dtype=torch.float32)
        dist.all_reduce(tensor, op=op)
        return tensor.item()

    def gather(self, value: object) -> list:
        """Collect small host metadata outside the timed path."""
        if self.size == 1:
            return [value]
        values = [None] * self.size
        dist.all_gather_object(values, value)
        return values

    def parallelize(self, model: torch.nn.Module) -> torch.nn.Module:
        """Wrap replicated training forwards or shard the native model in place."""
        if self.size > 1 and self.strategy == "ddp":
            devices = None if self.kind == "cpu" else [self.device.index]
            return torch.nn.parallel.DistributedDataParallel(
                model, device_ids=devices, find_unused_parameters=True, gradient_as_bucket_view=True,
            )
        if self.size > 1:
            if self.kind == "npu" and self.name == "torch":
                padded = sum(((p.size(0) + self.size - 1) // self.size) * self.size * p[0].numel()
                             for p in model.parameters() if p.requires_grad and p.ndim and p.numel())
                self.large_npu_group = padded >= 2**31
            self.impl.shard(model, self.kind, self.size)
        return model

    def backward(self, loss: torch.Tensor) -> None:
        """Use rank-wise packing for oversized native FSDP2 buffers on Ascend."""
        if self.large_npu_group:
            with self.impl.LargeNpuGradients():
                loss.backward()
        else:
            loss.backward()

    def clip(self, model: torch.nn.Module, limit: float) -> float:
        """Use native clipping for complete gradients and reduce squared norms for shards."""
        if self.size == 1 or self.strategy == "ddp":
            parameters = getattr(model, "clip_parameters", model.parameters)
            params = [p for p in parameters() if p.grad is not None]
            if not params:
                raise ValueError("No gradients")
            return torch.nn.utils.clip_grad_norm_(params, limit, error_if_nonfinite=True).item()
        self.impl.finish_backward()
        if hasattr(model, "clip_sharded_gradients"):
            return model.clip_sharded_gradients(limit)
        grads = [local(p.grad) for p in model.parameters() if p.grad is not None]
        if not grads:
            raise ValueError("No gradients")
        square = torch.stack([torch.linalg.vector_norm(g.float()).square() for g in grads]).sum()
        dist.all_reduce(square)
        norm = square.sqrt()
        if not torch.isfinite(norm):
            raise FloatingPointError("Nonfinite gradient norm")
        scale = (limit / (norm + 1e-6)).clamp(max=1)
        for grad in grads:
            grad.mul_(scale)
        return norm.item()


@contextmanager
def init_backend(cfg: dict):
    """Own the process group only for this job."""
    backend = Backend(cfg)
    if backend.size > 1:
        dist.init_process_group({"npu": "hccl", "cuda": "nccl", "cpu": "gloo"}[backend.kind])
    try:
        yield backend
    finally:
        if backend.size > 1:
            dist.destroy_process_group()
