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

"""One process per device, with the selected root FSDP implementation."""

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
        self.device = torch.device(self.kind)
        self.api = None
        self.large_npu_group = False
        if self.kind != "cpu":
            self.api = getattr(torch, self.kind)
            self.device = torch.device(self.kind, int(os.getenv("LOCAL_RANK", "0")))
            self.api.set_device(self.device)
        if self.size > 1 and self.kind == "cpu":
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
        """Shard only at the root so native joint forward calls remain valid."""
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
        """Clip once across all root shards, with no replicated trainable parameters."""
        if self.size > 1:
            self.impl.finish_backward()
        grads = [local(p.grad) for p in model.parameters() if p.grad is not None]
        if not grads:
            raise ValueError("No gradients")
        square = torch.stack([torch.linalg.vector_norm(g.float()).square() for g in grads]).sum()
        if self.size > 1:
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
        dist.init_process_group("hccl" if backend.kind == "npu" else "nccl")
    try:
        yield backend
    finally:
        if backend.size > 1:
            dist.destroy_process_group()
