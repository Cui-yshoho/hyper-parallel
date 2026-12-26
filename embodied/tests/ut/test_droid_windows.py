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

"""Unit checks for the DROID action-policy input convention."""

import unittest

import torch

from embodied.models.cosmos3_nano.processor import ACTIONS, CAMERAS, STATES, prepare


class TestDroidWindows(unittest.TestCase):
    """Check camera tiling, temporal alignment and gripper orientation."""

    def setUp(self):
        self.sample = {key + "_is_pad": torch.zeros(32 if key in ACTIONS else 33, dtype=torch.bool)
                       for key in (*CAMERAS, *STATES, *ACTIONS)}
        for name, value in zip(CAMERAS, (0.0, 1.0, 0.5)):
            self.sample[name] = torch.tensor(value).expand(33, 3, 360, 640)
        self.sample[STATES[0]] = torch.zeros(33, 7)
        self.sample[STATES[1]] = torch.ones(33)
        self.sample[ACTIONS[0]] = torch.arange(1, 33).float().view(-1, 1).expand(32, 7)
        self.sample[ACTIONS[1]] = torch.full((32,), 0.25)

    def test_observations_and_actions(self):
        sample = prepare(self.sample)
        video = sample["video"]
        self.assertEqual(tuple(video.shape), (3, 33, 540, 640))
        self.assertEqual(video.dtype, torch.uint8)
        self.assertEqual(video[0, 0, 0, 0].item(), 0)
        self.assertEqual(video[0, 0, -1, 0].item(), 255)
        self.assertEqual(video[0, 0, -1, -1].item(), 127)
        actions = sample["action"]
        self.assertEqual(tuple(actions.shape), (33, 8))
        torch.testing.assert_close(actions[:, 0], torch.arange(33).float())
        torch.testing.assert_close(actions[0], torch.zeros(8))
        torch.testing.assert_close(actions[1:, -1], torch.full((32,), 0.75))

    def test_partial_window(self):
        self.sample[ACTIONS[1] + "_is_pad"][-1] = True
        with self.assertRaisesRegex(ValueError, "Partial DROID"):
            prepare(self.sample)
