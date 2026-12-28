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

"""Load the native architecture without initializing billions of temporary weights."""

from pathlib import Path

from accelerate import init_empty_weights
from openwam.train.utils.checkpointing import find_latest_weights
from openwam.train.utils.ckpt_model_loader import build_architecture_from_ckpt_dir


def load_architecture(path: Path) -> tuple:
    """Let OpenWAM bind native safetensors only after leaving the meta context."""
    with init_empty_weights():
        _, net, cfg = build_architecture_from_ckpt_dir(str(path), weights_required=False)
    if cfg.get("edge_action_positions", False):
        from ..cosmos3_edge.position import enable_action_positions

        enable_action_positions(net)
    net.load_checkpoint(find_latest_weights(run_dir=str(path)), strict=True)
    if any(p.is_meta for p in net.parameters()):
        raise ValueError("Incomplete OpenWAM checkpoint")
    return net, cfg
