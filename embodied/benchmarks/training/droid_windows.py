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


"""Compare complete DROID input windows against NVIDIA's unaugmented action-policy reader."""

import argparse
import json
from pathlib import Path

import torch

from embodied.models.cosmos3_nano.processor import build_reader, prepare


def main() -> None:
    """Compare pixels, state and targets at the same episode and frame in two readers."""
    from cosmos_framework.data.generator.action.datasets.droid_lerobot_dataset import DROIDLeRobotDataset

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--windows", type=int, default=4)
    args = parser.parse_args()
    reference = DROIDLeRobotDataset(root=str(args.root), fps=15.0, chunk_length=32, mode="wam",
                                   action_space="joint_pos", use_state=True, viewpoint="concat_view",
                                   use_success_only=True, use_image_augmentation=False)
    reader = build_reader(args.root)
    if not 0 < args.windows <= len(reference):
        parser.error("Requested window count exceeds available training windows")
    for index in torch.linspace(0, len(reference) - 1, args.windows, dtype=torch.long).tolist():
        _, row, episode, frame = reference._resolve_index(index)
        expected = reference[index]
        sample = reader[row]
        if int(sample["episode_index"]) != episode or int(sample["frame_index"]) != frame:
            raise ValueError("DROID readers disagree on the source window")
        actual = prepare(sample)
        for key in ("video", "action"):
            torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)
        print(json.dumps(dict(episode=episode, frame=frame, observations=33, action_steps=32, cameras=3,
                              status="input_match")), flush=True)


if __name__ == "__main__":
    main()
