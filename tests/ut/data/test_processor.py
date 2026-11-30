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
"""Native grouped preprocessing retains raw samples and reader padding."""

from unittest import TestCase

import torch

from hyper_parallel.data.embodied.camera import CameraCanvas
from hyper_parallel.data.embodied.processor import VideoActionProcessor
from hyper_parallel.data.embodied.trajectory import regular_frame_offsets


class GroupedProcessor:
    """Exercise multiple vector groups and an in-place native action transform."""

    shape_meta = {
        "images": [{"key": "left"}, {"key": "right"}],
        "action": [{"key": "arm", "raw_shape": 2}, {"key": "gripper", "raw_shape": 1}],
        "state": [{"key": "default", "raw_shape": 4}],
    }

    def preprocess(self, inputs: dict) -> dict:
        """Mutate input actions as native padding transforms may do."""
        action = torch.cat(list(inputs["action"].values()), dim=-1)
        inputs["action"]["arm"].zero_()
        return {
            "pixel_values": torch.stack(list(inputs["images"].values())), "action": action,
            "proprio": inputs["state"]["default"], "instruction": inputs["task"],
            "action_is_pad": inputs["action_is_pad"], "image_is_pad": inputs["image_is_pad"],
        }


class TestVideoActionProcessor(TestCase):
    """Check common grouping and canvas assembly without a model dependency."""

    def test_grouping_layout_and_padding(self) -> None:
        """Retain vector ordering, temporal padding and the reader's original actions."""
        offsets = regular_frame_offsets({"action": (2, 1), "observation.state": (3, 1)})
        processor = VideoActionProcessor(
            GroupedProcessor(), offsets, CameraCanvas(4, 2, [[0, 0, 2, 2], [2, 0, 2, 2]]), "Task {task}",
        )
        sample = {
            "action": torch.arange(6).view(2, 3).float(), "observation.state": torch.ones(3, 4),
            "task": "move", "index": 0, "action_is_pad": torch.tensor([False, True]),
            "observation.state_is_pad": torch.tensor([False, False, True]),
            "observation.images.left": torch.zeros(2, 3, 2, 2),
            "observation.images.right": torch.ones(2, 3, 2, 2),
            "observation.images.left_is_pad": torch.tensor([False, True]),
        }
        original = sample["action"].clone()
        output, = processor(sample)
        torch.testing.assert_close(sample["action"], original)
        torch.testing.assert_close(output["action"], original)
        self.assertEqual(output["video"].shape, (3, 2, 2, 4))
        torch.testing.assert_close(output["video"][..., :2], -torch.ones(3, 2, 2, 2))
        torch.testing.assert_close(output["video"][..., 2:], torch.ones(3, 2, 2, 2))
        self.assertEqual(output["proprio"].shape, (2, 4))
        self.assertEqual(output["prompt"], "Task move")
        self.assertIs(output["action_is_pad"], sample["action_is_pad"])
        self.assertIs(output["image_is_pad"], sample["observation.images.left_is_pad"])
