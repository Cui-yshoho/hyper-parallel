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

"""Cover the controller conventions and rendering boundaries of the LIBERO benchmark."""

from collections import deque
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from benchmarks.training.nano_libero import controller_command, replay_frequencies, spatial_formatter
from benchmarks.training.policy_libero import ChunkEnvironment, execution_steps, load_policy
from embodied.models.pi05.libero import controller_action
from embodied.evaluation.wam_libero import WamPolicy, controller_actions, eef_state, execution_prefix


class TestPolicyLibero(unittest.TestCase):
    """Check the adapter independently of optional simulator and training dependencies."""

    def test_execution_steps(self):
        for model, default, size in [("fastwam", 10, 32), ("openwam_alpha", 32, 32),
                                     ("cosmos3_edge", 32, 32), ("cosmos3_nano", 16, 16), ("groot_n17", 16, 40)]:
            self.assertEqual(execution_steps(model, None), default)
            self.assertEqual(execution_steps(model, 8), 8)
            for invalid in (0, -1, size + 1):
                with self.assertRaises(ValueError):
                    execution_steps(model, invalid)
        with self.assertRaises(ValueError):
            execution_steps("pi05", 8)

    def test_rotation_and_finger_sign(self):
        angle = 0.25
        robot = {"eef": {"pos": [-0.4, 0.2, 0.1], "quat": [0, 0, np.sin(angle / 2), np.cos(angle / 2)]},
                 "gripper": {"qpos": [0.04, -0.04]}}
        opened = eef_state(robot)
        robot["gripper"]["qpos"] = [0.0, 0.0]
        closed = eef_state(robot)
        expected = [[-0.4, 0.2, 0.1, 0, 0, angle, grip] for grip in [-1, 1]]
        np.testing.assert_allclose(controller_actions(np.stack([opened, closed])), expected, atol=1e-6)

    def test_pi05_gripper(self):
        for flag, command in ((0, 1), (0.03, 1), (0.95, -1), (1, -1)):
            raw = np.array([0.1, -0.3, 0, 0, 0, 0.15, flag], dtype=np.float32)
            original = raw.copy()
            action = controller_action(raw)
            np.testing.assert_array_equal(action[:6], raw[:6])
            np.testing.assert_array_equal(original, raw)
            self.assertEqual(action[-1], command)
        with self.assertRaises(ValueError):
            controller_action(np.full(7, np.nan))

    def test_nano_replay_is_bound_to_the_export(self):
        """Reject mismatched or partial historical records without overwriting initialized buffers."""
        net = torch.nn.Module()
        net.rotary = torch.nn.Module()
        net.diffusion = torch.nn.Module()
        net.rotary.register_buffer("inv_freq", torch.ones(2), persistent=False)
        net.diffusion.register_buffer("_timestep_frequencies", torch.ones(3), persistent=False)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "model").mkdir()
            (root / "model/.metadata").write_bytes(b"export")
            record = root / "legacy.json"
            buffers = {"rotary.inv_freq": [0.5, -0.25], "diffusion._timestep_frequencies": [1., 2.]}
            data = dict(dcp_metadata_sha256=hashlib.sha256(b"export").hexdigest(), buffers=buffers)
            record.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "Invalid frequency"):
                replay_frequencies(net, root, record)
            self.assertEqual(net.rotary.inv_freq[0], 1)
            buffers["diffusion._timestep_frequencies"].append(3.)
            record.write_text(json.dumps(data))
            key = replay_frequencies(net, root, record)
            self.assertEqual(key["replay_sha256"], hashlib.sha256(record.read_bytes()).hexdigest())
            self.assertEqual(net.rotary.inv_freq[0], 0.5)
            self.assertFalse(net.state_dict())
            (root / "model/.metadata").write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "another checkpoint"):
                replay_frequencies(net, root, record)
            (root / "frequencies.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "override"):
                replay_frequencies(net, root, record)
            with self.assertRaisesRegex(ValueError, "requires Cosmos3-Nano"):
                load_policy("fastwam", root, None, nano_replay=record)

    def test_nano_spatial_prompt(self):
        original = {"ai_caption": "put the bowl on the plate", "viewpoint": "concat_view"}
        result = spatial_formatter(dict)(original)
        self.assertEqual(result["ai_caption"], original["ai_caption"])
        self.assertEqual(result["viewpoint"], "concat_view")
        self.assertNotIn("additional_view_description", original)
        self.assertIn("wrist-mounted camera", result["additional_view_description"])
        with self.assertRaises(ValueError):
            load_policy("groot_n17", None, None, nano_legacy_prompt=True)

    def test_nano_gripper(self):
        for flag, binary, continuous in ((0.45, 1, 0.1), (0.5, 0, 0), (0.55, -1, -0.1), (1.2, -1, -1)):
            delta = np.array([0.02, 0.1, 0.5, 0, 0.2, 0.1, flag], dtype=np.float32)
            for mode, expected in ((True, binary), (False, continuous)):
                command = controller_command(delta, binary=mode)
                np.testing.assert_array_equal(command[:6], delta[:6])
                self.assertAlmostEqual(command[-1], expected, places=6)
        with self.assertRaises(ValueError):
            controller_command(np.full(7, np.nan), binary=True)
        with self.assertRaises(ValueError):
            load_policy("fastwam", None, None, nano_gripper="binary")

    def test_gripper_vote(self):
        chunk = np.ones((6, 7), dtype=np.float32)
        chunk[:3, -1] = [-0.7, 0.1, 0.1]
        out = execution_prefix(chunk, 3, gripper_vote=True)
        np.testing.assert_array_equal(out[:, -1], [-1, -1, -1])
        np.testing.assert_array_equal(out[:, :6], chunk[:3, :6])
        np.testing.assert_array_equal(execution_prefix(chunk, 3), chunk[:3])
        self.assertAlmostEqual(chunk[0, -1], -0.7)
        with self.assertRaises(ValueError):
            execution_prefix(chunk, 7)

    def test_invalid_rotation(self):
        for chunk in (np.zeros((32, 10)), np.zeros((32, 7)), np.full((32, 10), np.nan)):
            with self.assertRaises(ValueError):
                controller_actions(chunk)

    def test_render_only_when_consumed(self):
        sim = SimpleNamespace(render=lambda **kwargs: np.ones((2, 3, 3), dtype=np.uint8))
        env = SimpleNamespace(task_description="task", _env=SimpleNamespace(env=SimpleNamespace(sim=sim)),
                              step=lambda action: sim.render(height=2, width=3))
        policy = object.__new__(WamPolicy)
        policy.queue = deque([1])
        runner = ChunkEnvironment(env, policy)
        self.assertFalse(runner.step(None).any())
        self.assertTrue(sim.render().all())
        policy.reset()
        self.assertTrue(runner.step(None).all())
