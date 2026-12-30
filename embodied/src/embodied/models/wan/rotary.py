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

"""Compensated Wan rotary multiplication for BF16 training on Ascend."""

import torch


def split_frequencies(freqs, device):
    """Prepare host coefficients once per window, shared by all video or action layers."""
    # Split each FP64 coefficient into 16 significant bits and a residual.
    # BF16 × the high part then fits exactly in an FP32 significand.
    table = torch.view_as_real(freqs).cpu()
    high = table.float().view(torch.int32).bitwise_and(-256).view(torch.float32)
    low = (table - high.double()).float()
    return high.to(device), low.to(device)


def _sum_products(a, b, c, d):
    # TwoSum recovers the rounding error of the dominant addition.
    value = a + b
    delta = value - a
    error = (a - (value - delta)) + (b - delta)
    return value + (error + (c + d))


def _apply_rotation(x, high, low, heads, inverse):
    real, imag = x.float().reshape(*x.shape[:2], heads, -1, 2).unbind(-1)
    cos, sin = high.unbind(-1)
    dc, ds = low.unbind(-1)
    if inverse:
        sin, ds = -sin, -ds
    a = _sum_products(real * cos, -imag * sin, real * dc, -imag * ds)
    b = _sum_products(imag * cos, real * sin, imag * dc, real * ds)
    return torch.stack((a, b), -1).flatten(2).to(x.dtype)


class Rotation(torch.autograd.Function):
    """Apply the conjugate rotation directly in backward with the same compensated arithmetic."""

    @staticmethod
    def forward(ctx, x, high, low, heads):
        ctx.save_for_backward(high, low)
        ctx.heads = heads
        return _apply_rotation(x, high, low, heads, False)

    @staticmethod
    def backward(ctx, grad):
        high, low = ctx.saved_tensors
        return _apply_rotation(grad, high, low, ctx.heads, True), None, None, None
