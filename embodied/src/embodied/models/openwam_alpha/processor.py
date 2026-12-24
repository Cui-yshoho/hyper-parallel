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

"""Read synchronized LIBERO windows in OpenWAM's native EEF representation."""

import json
from pathlib import Path

from lerobot.datasets.lerobot_dataset import LeRobotDataset

from embodied.data.trajectory import TrajectoryWindow


def build_data(root: Path) -> tuple:
    """Honor upstream train split and excluded episodes before sampling windows."""
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    start, stop = map(int, info["splits"]["train"].split(":"))
    exclusions = root / "meta/excluded_episodes.json"
    excluded = set(json.loads(exclusions.read_text())["episode_indices"]) if exclusions.exists() else set()
    episodes = [i for i in range(start, stop) if i not in excluded]
    if not episodes:
        raise ValueError("No usable training episodes")
    window = TrajectoryWindow(
        action_steps=32, video_stride=4, camera_layout=["observation.images.image", "observation.images.image2", None],
        height=384, width=320, output_dim=80, action_indices=list(range(10)),
        stats_file="meta/libero_normalization_stats.npy", action_stats_key="eef", state_stats_key="eef_state",
        unchanged_dimensions=[3, 4, 5, 6, 7, 8], representation="native_delta_eef10",
        gripper_convention="minus1_closed_plus1_open",
    )
    times = {key: [i / info["fps"] for i in offsets] for key, offsets in window.frame_offsets.items()}
    dataset = LeRobotDataset("local/openwam-libero", root=root, delta_timestamps=times, video_backend="pyav",
                             episodes=episodes if len(episodes) != info["total_episodes"] else None, return_uint8=True)
    return dataset, window.bind(root)
