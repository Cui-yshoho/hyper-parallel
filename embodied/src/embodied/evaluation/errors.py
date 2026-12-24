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

"""Offline error summaries in the caller's restored action and pixel spaces."""

import torch


def _summary(errors: torch.Tensor, valid: torch.Tensor, axes: tuple) -> dict:
    if valid.dtype != torch.bool or valid.shape != errors.shape:
        raise ValueError("Expected a boolean mask matching the error tensor")
    if not torch.isfinite(errors[valid]).all():
        raise ValueError("Nonfinite valid prediction or target")
    count = valid.sum(dim=axes)
    total = errors.masked_fill(~valid, 0).sum(dim=axes)
    return {"counts": count.tolist(), "mae": [s / n if n else None for s, n in zip(total.tolist(), count.tolist())]}


def action_errors(prediction: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> dict:
    """Measure each action dimension in physical units after native inverse normalization."""
    if prediction.shape != target.shape or target.ndim != 3:
        raise ValueError("Expected matching [batch, time, action] tensors")
    return _summary((prediction.float() - target.float()).abs(), valid, (0, 1))


def video_errors(prediction: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> dict:
    """Measure each target frame of [batch, time, channel, height, width], excluding conditioning frames."""
    if prediction.shape != target.shape or target.ndim != 5:
        raise ValueError("Expected matching [batch, time, channel, height, width] tensors")
    errors = (prediction.float() - target.float()).abs().mean(dim=(2, 3, 4))
    return _summary(errors, valid, (0,))
