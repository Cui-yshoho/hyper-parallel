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

"""Regression tests for episode splits, evaluation isolation and NPU determinism."""

import random
import unittest

import numpy as np
import torch

from benchmarks.training.continuity import deterministic_mode
from benchmarks.training.native_trace import Trace
from embodied.config import load_config
from benchmarks.training.convergence import check_supervision, controller_target, isolated_rng, partition


class TestConvergence(unittest.TestCase):
    """Guard against training leakage and evaluation-induced changes in updates."""

    def test_controller_target(self) -> None:
        """Keep arm coordinates intact and compare binary gripper labels in simulator space."""
        for flag, command in ((0, 1), (1, -1)):
            action = torch.tensor([0.2, 0.1, -0.4, 0.0, 0.3, -0.2, flag])
            target = controller_target(action)
            self.assertTrue(torch.equal(target[:6], action[:6]))
            self.assertEqual(target[-1].item(), command)
            self.assertEqual(action[-1].item(), flag)
        with self.assertRaises(ValueError):
            controller_target(torch.full((7,), 0.5))

    def test_recipe_order(self) -> None:
        """Use shuffled training by default while retaining sequential checkpoint compatibility."""
        paths = ["pretrained=/model", "data.path=/data", "model_args.processor_path=/processor"]
        self.assertTrue(load_config("groot_n17", paths)["training"]["shuffle"])
        previous = load_config("groot_n17", [*paths, "training.shuffle=false"])
        self.assertFalse(previous["training"]["shuffle"])

    def test_preprocessing_seed(self) -> None:
        """Two independent GR00T readers should see the same random transforms per step."""
        trace = object.__new__(Trace)
        trace.model, trace.plan = "groot_n17", {"seed": 42}
        original = random.getstate(), np.random.get_state(), torch.get_rng_state()
        try:
            draws = []
            for step in (0, 1, 0):
                trace.steps = step
                trace.seed_preprocessing()
                draws.append((random.random(), np.random.rand(), torch.rand(1).item()))
            self.assertEqual(draws[0], draws[2])
            self.assertNotEqual(draws[0], draws[1])
        finally:
            random.setstate(original[0])
            np.random.set_state(original[1])
            torch.set_rng_state(original[2])

    def test_task_holdout(self) -> None:
        """Withhold one complete episode per task, including every unobserved frame."""
        episodes = [dict(episode_index=i, dataset_from_index=i * 8, dataset_to_index=(i + 1) * 8, tasks=[task])
                    for i, task in enumerate(("a", "a", "b", "b"))]
        train, held = partition(episodes, 32)
        self.assertEqual(train, list(range(8)) + list(range(16, 24)))
        self.assertEqual(held, [(8, 1), (10, 1), (12, 1), (14, 1), (24, 3), (26, 3), (28, 3), (30, 3)])
        for rows, length in [(episodes[:3], 24), (episodes[1:], 32), (episodes, 33)]:
            with self.assertRaises(ValueError):
                partition(rows, length)

    def test_tail_supervision(self) -> None:
        """Detect incorrect mask locations, normalization, and nonzero padding."""
        item = dict(action=torch.ones(40, 7), action_is_pad=torch.arange(40) > 0)
        stats = dict(min=[0.] * 7, max=[4.] * 7)
        inputs = dict(action=torch.zeros(1, 40, 132), action_mask=torch.zeros(1, 40, 132),
                      embodiment_id=torch.tensor([2]))
        inputs["action_mask"][0, 0, :7] = 1
        inputs["action"][0, 0, :7] = -0.5
        check_supervision(item, inputs, 7, stats)
        for key, value in (("action_mask", inputs["action_mask"].roll(1, dims=1)),
                           ("action", -inputs["action"]), ("action", inputs["action"] + 1),
                           ("embodiment_id", torch.tensor([0]))):
            with self.subTest(field=key), self.assertRaises(ValueError):
                check_supervision(item, dict(inputs, **{key: value}), 7, stats)

    def test_short_supervision(self) -> None:
        """Shorter action sequences must leave the rest of the native tensor unsupervised."""
        self.assertEqual(load_config("groot_n17", [])["model_args"]["chunk_size"], 40)
        for value in ("0", "41", "true", "3.5"):
            with self.assertRaises(ValueError):
                load_config("groot_n17", [f"model_args.chunk_size={value}"])
        chunk = load_config("groot_n17", ["model_args.chunk_size=16"])["model_args"]["chunk_size"]
        item = dict(action=torch.ones(16, 7), action_is_pad=torch.arange(16) >= 15)
        stats = dict(min=[0.] * 7, max=[2.] * 7)
        inputs = dict(action=torch.zeros(1, 40, 132), action_mask=torch.zeros(1, 40, 132),
                      embodiment_id=torch.tensor([2]))
        inputs["action_mask"][0, :15, :7] = 1
        check_supervision(item, inputs, 105, stats, chunk_size=chunk)
        inputs["action_mask"][0, 16, :7] = 1
        with self.assertRaises(ValueError):
            check_supervision(item, inputs, 112, stats, chunk_size=chunk)

    def test_rng_restore_on_error(self) -> None:
        """An aborted validation must also leave all four streams unchanged."""
        device = torch.Generator()
        before = random.getstate(), np.random.get_state(), torch.get_rng_state(), device.get_state()

        class Api:
            get_rng_state = device.get_state
            set_rng_state = device.set_state

        with self.assertRaisesRegex(ValueError, "stop"):
            with isolated_rng(Api()):
                random.random()
                np.random.rand()
                torch.rand(1)
                torch.rand(1, generator=device)
                raise ValueError("stop")
        self.assertEqual(before[0], random.getstate())
        np.testing.assert_equal(before[1], np.random.get_state())
        self.assertTrue(torch.equal(before[2], torch.get_rng_state()))
        self.assertTrue(torch.equal(before[3], device.get_state()))

    def test_deterministic_mode(self) -> None:
        """Keep the NPU workaround scoped to the verified WAM plans."""
        for model in ("openwam_alpha", "fastwam", "pi05", "groot_n17", "smoke"):
            for device in ("npu", "cuda"):
                plan = dict(model=model, hardware=dict(device=device))
                expected = model in ("openwam_alpha", "fastwam") and device == "npu"
                self.assertEqual(deterministic_mode(plan, None), expected)
                for flag in (True, False):
                    self.assertEqual(deterministic_mode(plan, flag), flag)
