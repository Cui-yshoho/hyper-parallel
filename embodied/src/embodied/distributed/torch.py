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

"""Native PyTorch backend with no Hyper dependency."""

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard


def shard(model, device: str, size: int) -> None:
    """Wrap the root with FSDP2."""
    mesh = init_device_mesh(device, (size,))
    if hasattr(model, "shard_for_training"):
        model.shard_for_training(mesh)
        return
    frozen = {p for p in model.parameters() if not p.requires_grad}
    reshard = getattr(model, "reshard_units_after_forward", False)
    for unit in getattr(model, "fsdp_units", tuple)():
        fully_shard(unit, mesh=mesh, ignored_params=frozen.intersection(unit.parameters()),
                    reshard_after_forward=reshard)
    fully_shard(model, mesh=mesh, ignored_params=frozen, reshard_after_forward=False)


def finish_backward() -> None:
    """PyTorch completes gradient reductions through its own backward hooks."""


def pack_gradients(tensors: list, chunks: int, out) -> None:
    """Pack root gradients by rank with zero padding on uneven leading dimensions."""
    offset = 0
    for tensor in tensors:
        rows = (tensor.shape[0] + chunks - 1) // chunks
        width = rows * tensor[0].numel()
        for rank in range(chunks):
            part = tensor[rank * rows:(rank + 1) * rows].reshape(-1)
            dest = out[rank].narrow(0, offset, width)
            dest[:part.numel()].copy_(part)
            if part.numel() < width:
                dest[part.numel():].zero_()
        offset += width
    if offset != out.shape[1]:
        raise RuntimeError("FSDP2 gradient packing size mismatch")


class LargeNpuGradients(TorchDispatchMode):
    """Scope the large-buffer fallback to PyTorch FSDP2 backward on Ascend."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.ops.fsdp.chunk_cat.default:
            tensors, dim, chunks = args
            out = kwargs["out"]
            if dim == 0 and out.numel() >= 2**31:
                pack_gradients(tensors, chunks, out)
                return None
        return func(*args, **kwargs)
