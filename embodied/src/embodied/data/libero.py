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


"""LIBERO v3 policy windows without a LeRobot train pipeline."""

import json
from pathlib import Path

from lerobot.datasets.lerobot_dataset import LeRobotDataset


def action_windows(root: Path, config, *, return_uint8: bool = False):
    """Read the action horizon specified by the policy."""
    fps = json.loads((root / "meta/info.json").read_text())["fps"]
    times = {"action": [i / fps for i in config.action_delta_indices]}
    return LeRobotDataset("nvidia/LIBERO_LeRobot_v3", root=root, delta_timestamps=times,
                          video_backend="pyav", return_uint8=return_uint8)
