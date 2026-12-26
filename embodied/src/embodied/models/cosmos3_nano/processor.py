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


"""Unaugmented Cosmos3-Nano action-policy windows for the 640×360 DROID release."""

from pathlib import Path

import torch
from torch.nn import functional as F

CAMERAS = ("observation.image.wrist_image_left", "observation.image.exterior_image_1_left",
           "observation.image.exterior_image_2_left")
STATES = ("observation.state.joint_positions", "observation.state.gripper_position")
ACTIONS = ("action.joint_position", "action.gripper_position")


def build_reader(root: Path):
    """Read 33 observations and 32 absolute joint actions at the native 15 Hz rate."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    offsets = {key: [i / 15 for i in range(32 if key in ACTIONS else 33)] for key in (*CAMERAS, *STATES, *ACTIONS)}
    return LeRobotDataset("local", root=root / "success", revision="local", delta_timestamps=offsets,
                          tolerance_s=2e-4, video_backend="pyav", return_uint8=False)


def prepare(sample: dict) -> dict:
    """Place the initial state before action targets and convert grippers to the policy convention."""
    for key in (*CAMERAS, *STATES, *ACTIONS):
        if sample[key + "_is_pad"].any():
            raise ValueError(f"Partial DROID window for {key}")
    wrist, left, right = (sample[key] for key in CAMERAS)
    if any(x.shape != (33, 3, 360, 640) or x.dtype != torch.float32 for x in (wrist, left, right)):
        raise ValueError("Expected 33 decoded RGB observations per DROID camera")
    tiles = [F.interpolate(x, size=(180, 320), mode="bilinear", align_corners=False) for x in (left, right)]
    video = torch.cat((wrist, torch.cat(tiles, dim=-1)), dim=-2)
    video = video.mul(255).clamp(0, 255).to(torch.uint8).permute(1, 0, 2, 3)
    joints = torch.cat((sample[STATES[0]][:1], sample[ACTIONS[0]]))
    gripper = torch.cat((sample[STATES[1]][:1], sample[ACTIONS[1]]))
    if joints.shape != (33, 7) or gripper.shape != (33,):
        raise ValueError("Expected one initial state and 32 joint position targets")
    return {"video": video, "action": torch.cat((joints, (1 - gripper).unsqueeze(-1)), dim=-1).float()}
