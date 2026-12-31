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

"""Numerics for the NVIDIA N1.7 checkpoint trained with Qwen3-VL in Transformers 4.57."""

import torch


def position_weights(grid, side, merge):
    """Interpolate on the original CPU linspace, then reorder into spatial merge blocks."""
    taps, weights = [], []
    for frames, height, width in grid.cpu().tolist():
        row = torch.linspace(0, side - 1, height, device="cpu", dtype=torch.float32)
        col = torch.linspace(0, side - 1, width, device="cpu", dtype=torch.float32)
        y, x = torch.meshgrid(row, col, indexing="ij")
        coords = torch.stack((y, x)).reshape(2, height // merge, merge, width // merge, merge)
        y, x = coords.transpose(2, 3).reshape(2, -1).repeat(1, frames)
        top, left = y.long(), x.long()
        bottom, right = (top + 1).clamp(max=side - 1), (left + 1).clamp(max=side - 1)
        u, v = y - top, x - left
        taps.append(torch.stack([top * side + left, top * side + right,
                                 bottom * side + left, bottom * side + right], 1))
        weights.append(torch.stack([(1 - u) * (1 - v), (1 - u) * v, u * (1 - v), u * v], 1))
    return torch.cat(taps).to(grid.device), torch.cat(weights).to(grid.device)
