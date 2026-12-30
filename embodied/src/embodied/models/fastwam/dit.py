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

"""Fast-WAM expert pair and first-frame attention mask (see LICENSE.FastWAM)."""

import torch
from torch import nn

from ..wan.dit import Expert, frequencies, joint_forward


def joint_mask(video, first, actions):
    """Video cannot read actions. Action tokens can only see the initial frame and each other."""
    n = video.shape[1]
    mask = torch.zeros(n + actions, n + actions, dtype=torch.bool, device=video.device)
    mask[:, :first] = True
    mask[first:n, first:n] = True
    mask[n:, n:] = True
    return mask


class Mixture(nn.Module):
    """The two experts share a head layout and one attention operation per layer."""

    def __init__(self, cfg, device):
        super().__init__()
        video, action = cfg.video_dit_config, cfg.action_dit_config
        if any(video[k] != action[k] for k in ("num_heads", "attn_head_dim", "num_layers")):
            raise ValueError("FastWAM requires matching head layout and depth")
        self.heads = video.num_heads
        with torch.device("meta"):
            self.mixtures = nn.ModuleDict(dict(video=Expert(video, True), action=Expert(action, False)))
        d = video.attn_head_dim
        # Ascend splits the FP64 table on CPU before sending FP32 coefficients.
        if torch.device(device).type == "npu":
            device = "cpu"
        self.axes = tuple(frequencies(size).to(device) for size in (d - 2 * (d // 3), d // 3, d // 3))
        self.positions = frequencies(d).to(device)

    def forward(self, video, actions, vt, at, context, mask):
        vid, act = self.mixtures["video"], self.mixtures["action"]
        return joint_forward(vid, act, self.axes, self.positions, joint_mask, video, actions, vt, at, context, mask)
