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

from embodied.models.cosmos3_edge.position import enable_action_positions
from benchmarks.training.policy_convergence import cosine_rate, spatial_split, use_master_weights, validate


def episode(number, task="spatial"):
    return dict(episode_index=number, dataset_from_index=8 * number, dataset_to_index=8 * (number + 1), task=task)


class FixedPanelTest(unittest.TestCase):
    """Exercise the split and the actual evaluation loop without policy weights."""

    def test_edge_action_positions(self):
        """At initialization the original logits are unchanged. Position gradients and reload retain order."""
        def network():
            layer = torch.nn.Sequential()
            layer.add_module("W3", torch.nn.Linear(3, 5))
            return SimpleNamespace(action_backbone=SimpleNamespace(input_proj=layer))

        net = network()
        projection = net.action_backbone.input_proj
        inputs = torch.ones(2, 32, 3)
        original = projection(inputs).detach()
        enable_action_positions(net)
        self.assertTrue(torch.equal(projection(inputs), original))
        loss = (projection(inputs)[:, 0] - projection(inputs)[:, -1]).sum()
        loss.backward()
        with torch.no_grad():
            projection.action_positions.add_(projection.action_positions.grad, alpha=-0.001)
        restored = network()
        enable_action_positions(restored)
        layer = restored.action_backbone.input_proj
        layer.load_state_dict(projection.state_dict(), strict=True)
        self.assertTrue(torch.equal(projection(inputs), layer(inputs)))
        self.assertFalse(torch.equal(layer(inputs)[:, 0], layer(inputs)[:, -1]))
        with self.assertRaises(ValueError):
            layer(inputs[:, :16])
        with self.assertRaises(ValueError):
            enable_action_positions(net)

    def test_fp32_master(self):
        """Sub-BF16 increments must accumulate and the FP32 parameters must keep their own gradients."""
        low = torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16))
        high = torch.nn.Parameter(torch.ones(2))
        optimizer = torch.optim.AdamW([low, high], lr=0.0005, weight_decay=0)
        use_master_weights(optimizer)
        master, original = optimizer.param_groups[0]["params"]
        self.assertIs(original, high)
        for _ in range(10):
            low.grad = torch.ones_like(low)
            high.grad = torch.ones_like(high)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        self.assertTrue(torch.equal(master, high))
        self.assertTrue(torch.equal(low, high.bfloat16()))
        self.assertTrue((low < 1).all())
        low.grad = None
        optimizer.step()
        self.assertTrue(torch.equal(master, high))
        self.assertEqual(optimizer.state[master]["exp_avg"].dtype, torch.float32)

    def test_cosine_schedule(self):
        rates = [cosine_rate(i, 10, 1e-5, 2, 0.05) for i in range(1, 11)]
        self.assertEqual(rates[:2], [5e-6, 1e-5])
        self.assertAlmostEqual(rates[-1], 5e-7)
        self.assertTrue(all(x > y for x, y in zip(rates[1:], rates[2:])))
        self.assertEqual(cosine_rate(1, 10, 1e-5, 0, 0), 1e-5)
        for args in [(0, 10, 1, 2, 0), (1, 10, 1, 10, 0), (1, 10, float("nan"), 1, 0), (1, 10, 1, 1, 2)]:
            with self.assertRaises(ValueError):
                cosine_rate(*args)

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
