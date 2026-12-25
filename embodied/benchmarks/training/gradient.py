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

"""Compare every element of pre-clip FSDP gradients with independently reduced shards."""

import torch


def reference_shard(grad: torch.Tensor, rank: int, size: int) -> torch.Tensor:
    """Apply the root FSDP dim-0 chunk convention, including short or empty tails."""
    if size == 1:
        return grad.to("cpu", copy=True)
    rows = (grad.shape[0] + size - 1) // size
    return grad[rank * rows:(rank + 1) * rows].to("cpu", copy=True).contiguous()


def check_gradients(expected: dict, actual: dict, atol: float, rtol: float) -> dict:
    """Compare all active shards in bounded blocks, retaining the first divergent value."""
    if not expected or expected.keys() != actual.keys():
        raise ValueError("Different active gradients")
    result = dict(elements=0, mismatches=0, max_abs=0.0, first=None)
    for name, ref in expected.items():
        other = actual[name].detach()
        if ref.shape != other.shape or ref.dtype != other.dtype:
            raise ValueError(f"Gradient layout mismatch for {name}")
        blocks = zip(ref.reshape(-1).split(1 << 20), other.reshape(-1).split(1 << 20), strict=True)
        for i, (x, y) in enumerate(blocks):
            if not x.numel():
                continue
            x, y = x.float(), y.cpu().float()
            if not torch.isfinite(x).all() or not torch.isfinite(y).all():
                raise ValueError(f"Nonfinite gradient for {name}")
            diff = (x - y).abs()
            bad = diff > atol + rtol * x.abs()
            result["elements"] += x.numel()
            result["max_abs"] = max(result["max_abs"], diff.max().item())
            result["mismatches"] += int(bad.sum())
            if result["first"] is None and bad.any():
                j = int(bad.nonzero()[0])
                result["first"] = dict(parameter=name, index=i * (1 << 20) + j, expected=x[j].item(),
                                       actual=y[j].item())
    return result
