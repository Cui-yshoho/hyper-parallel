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

"""Optional action order for the Cosmos3-Edge single-system LIBERO policy."""

import torch


def _add_positions(module, _inputs, tokens):
    if tokens.ndim != 3 or tokens.shape[1:] != module.action_positions.shape:
        raise ValueError("Expected the full 32-step Edge action sequence")
    # Scale the residual so small AdamW steps can move it above BF16 rounding noise.
    return tokens + 16 * module.action_positions.to(tokens.dtype)


def enable_action_positions(net):
    """Learn one offset per action slot without changing the original checkpoint at initialization."""
    projection = net.action_backbone.input_proj
    if hasattr(projection, "action_positions"):
        raise ValueError("Edge action positions are already enabled")
    weight = projection.W3.weight
    positions = weight.new_zeros((32, weight.shape[0]))
    projection.register_parameter("action_positions", torch.nn.Parameter(positions))
    projection.register_forward_hook(_add_positions)
