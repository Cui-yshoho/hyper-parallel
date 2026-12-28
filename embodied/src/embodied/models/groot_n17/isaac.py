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

from functools import wraps

import torch
from torch.overrides import TorchFunctionMode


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


def _grid(module, args, kwargs):
    grid = kwargs["grid_thw"] if "grid_thw" in kwargs else args[1]
    positions = position_weights(grid, module.num_grid_per_side, module.spatial_merge_size)
    kwargs["interp_indices"], kwargs["interp_weights"] = positions
    return args, kwargs


def _fp32_patch(_module, _args, output):
    # 4.57 adds FP32 positions directly to BF16 patches. TF5 casts positions to the patch dtype.
    return output.float()


class _ActionNoise(TorchFunctionMode):
    """Use Isaac's randn kernel for the standard-normal action tensor on this thread."""

    def __init__(self, shape):
        super().__init__()
        self.shape = shape

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if (func is torch.normal and not args and kwargs.get("size") == self.shape
                and kwargs.get("mean") == 0 and kwargs.get("std") == 1
                and set(kwargs) == {"mean", "std", "size", "device", "dtype"}):
            return torch.randn(self.shape, device=kwargs["device"], dtype=kwargs["dtype"])
        return func(*args, **kwargs)


def use_isaac_numerics(policy):
    """Keep the checkpoint layout and the LeRobot reader, including its supervised mask."""
    core = policy._groot_model
    visual = core.backbone.visual
    if not hasattr(visual, "fast_pos_embed_interpolate"):
        if getattr(visual, "interpolation_mode", None) != "bilinear":
            raise ValueError("Unsupported Qwen3-VL position interpolation")
        visual.patch_embed.register_forward_hook(_fp32_patch)
        visual.register_forward_pre_hook(_grid, with_kwargs=True)
    head = core.action_head
    forward = head.forward

    @wraps(forward)
    def sample(backbone_output, action_input):
        with _ActionNoise(action_input.action.shape):
            return forward(backbone_output, action_input)

    head.forward = sample
