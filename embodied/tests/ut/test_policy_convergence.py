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

"""Check that held-out episodes and validation noise stay separate from training."""

import random
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from benchmarks.training.policy_convergence import spatial_split, validate


def episode(number, task="spatial"):
    return dict(episode_index=number, dataset_from_index=8 * number, dataset_to_index=8 * (number + 1), task=task)


class FixedPanelTest(unittest.TestCase):
    """Exercise the split and the actual evaluation loop without policy weights."""

    def test_split(self):
        train, held = spatial_split([episode(2), episode(1, "other"), episode(0)], {"spatial"}, 24)
        self.assertEqual(train, list(range(8)))
        self.assertEqual([r["index"] for r in held], [16, 18, 20, 22])
        self.assertEqual({r["episode"] for r in held}, {2})

    def test_bad_metadata(self):
        for spans in ([episode(0)], [episode(0), episode(2)], [episode(0), episode(1, "other")],
                      [episode(0), dict(episode(1), episode_index=0)]):
            with self.subTest(spans=spans), self.assertRaises(ValueError):
                spatial_split(spans, {"spatial"}, 8 * len(spans))

    def test_fixed_draws_and_weighting(self):
        class Policy(torch.nn.Sequential):
            def forward(self, inputs):
                return inputs, {"noise": torch.rand(()) + np.random.rand() + random.random()}

        model = Policy(torch.nn.Dropout())
        model[0].eval()
        backend = SimpleNamespace(api=torch, gather=lambda records: [records])
        trainer = SimpleNamespace(backend=backend, model=model, step=0)
        windows = [({"index": i}, float(i), i + 1) for i in range(2)]
        states = torch.get_rng_state(), random.getstate(), np.random.get_state()
        first = validate(trainer, windows, 2)
        self.assertEqual(first, validate(trainer, windows, 2))
        self.assertEqual(len(first["observations"]), 4)
        self.assertAlmostEqual(first["loss"], 2 / 3)
        self.assertTrue(model.training)
        self.assertFalse(model[0].training)
        self.assertTrue(torch.equal(states[0], torch.get_rng_state()))
        self.assertEqual(states[1], random.getstate())
        np.testing.assert_equal(states[2], np.random.get_state())
        with self.assertRaises(ValueError):
            validate(trainer, [({"index": 0}, float("nan"), 1)], 1)
        self.assertTrue(model.training)
        self.assertFalse(model[0].training)
