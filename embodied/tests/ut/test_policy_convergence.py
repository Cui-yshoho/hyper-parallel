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

import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from embodied import checkpoint
from embodied.config import load_config
from embodied.models.cosmos3_edge.position import enable_action_positions
from benchmarks.training.policy_convergence import (
    cosine_rate, schedule_offset, spatial_split, use_master_weights, validate,
)


def episode(number, task="spatial"):
    return dict(episode_index=number, dataset_from_index=8 * number, dataset_to_index=8 * (number + 1), task=task)


class FixedPanelTest(unittest.TestCase):
    """Exercise the split and the actual evaluation loop without policy weights."""

    def test_resume_prefix(self):
        from benchmarks.training.policy_convergence import resume_history

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "new"
            dest.mkdir()
            spec = dict(config=dict(training=dict(seed=42)), draws=1, held_out=[], global_batch=4)
            (root / "spec.json").write_text(json.dumps(spec))
            (root / "validation.json").write_text(json.dumps([dict(step=i) for i in (0, 2, 4)]))
            path = root / "training.jsonl"
            path.write_text("".join(json.dumps(dict(step=i, loss=i)) + "\n" for i in range(1, 5)))
            history, losses = resume_history(root / "resume-2", dest, 2, 0, [], 1, 4)
            self.assertEqual(losses, [1, 2])
            self.assertEqual([r["step"] for r in history], [0, 2])
            self.assertEqual(len((dest / "training.jsonl").read_text().splitlines()), 2)
            (dest / "training.jsonl").unlink()
            path.write_text(path.read_text().splitlines()[0] + "\n")
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                resume_history(root / "resume-2", dest, 2, 0, [], 1, 4)

    def test_warm_start_resume(self):
        """Resume the same cosine phase from a checkpoint, without the original export."""
        def config():
            cfg = load_config("openwam_alpha", ["training.steps=3000"])
            cfg["training"]["cosine_schedule"] = dict(total=3000, peak=1e-4, warmup=0, floor=0.)
            return cfg

        backend = SimpleNamespace(size=1, rank=0, gather=lambda step: [step], api=None)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "resume-2000"
            cfg = config()
            cfg["training"]["warm_start"] = str(Path(tmp) / "missing")
            offset = schedule_offset(cfg["training"], None, dict(steps=1000))
            model = torch.nn.Linear(2, 1)
            optimizer = torch.optim.AdamW(model.parameters())
            model(torch.ones(2)).sum().backward()
            optimizer.step()
            checkpoint.save(path, cfg, backend, model, optimizer, 2000)
            resumed = config()
            recovered = schedule_offset(resumed["training"], path, None)
            other = torch.nn.Linear(2, 1)
            restored = torch.optim.AdamW(other.parameters())
            step = checkpoint.restore(path, resumed, backend, other, restored)
            self.assertEqual((step, offset, recovered), (2000, 1000, 1000))
            for net, opt, settings in ((model, optimizer, cfg), (other, restored, resumed)):
                opt.param_groups[0]["lr"] = cosine_rate(step + 1 - settings["training"]["warm_start_step"],
                                                        **settings["training"]["cosine_schedule"])
                opt.zero_grad()
                net(torch.ones(2)).sum().backward()
                opt.step()
            self.assertEqual(resumed["training"]["cosine_schedule"]["total"], 2000)
            torch.testing.assert_close(model.state_dict(), other.state_dict(), rtol=0, atol=0)
            resumed["training"]["cosine_schedule"]["peak"] = 0.1
            with self.assertRaisesRegex(ValueError, "same assets"):
                checkpoint.restore(path, resumed, backend, other, restored)
            manifest = json.loads((path / "manifest.json").read_text())
            for invalid in (0, True, 2001, None):
                settings = manifest["signature"]["settings"]
                if invalid is None:
                    del settings["warm_start_step"]
                else:
                    settings["warm_start_step"] = invalid
                (path / "manifest.json").write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, "warm-start"):
                    schedule_offset(config()["training"], path, None)
            (path.parent / "spec.json").write_text(json.dumps(dict(config=cfg)))
            migrated = config()
            self.assertEqual(schedule_offset(migrated["training"], path, None), 1000)
            self.assertEqual(checkpoint.restore(path, migrated, backend, other, restored), 2000)

    def test_fastwam_legacy_optimizer(self):
        """Do not allow AdamW.load_state_dict to silently change the selected beta2."""
        cfg = load_config("fastwam", [])
        self.assertEqual(cfg["model_args"]["adam_beta2"], 0.95)
        for value in ("1.0", "0", "-0.1", "true", ".nan"):
            with self.assertRaises(ValueError):
                load_config("fastwam", [f"model_args.adam_beta2={value}"])
        backend = SimpleNamespace(size=1, rank=0, gather=lambda step: [step], api=None)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            model = torch.nn.Linear(2, 1)
            old = torch.optim.AdamW(model.parameters(), lr=1e-4, foreach=False)
            legacy = load_config("fastwam", ["model_args.adam_beta2=0.999"])
            del legacy["model_args"]["adam_beta2"]
            checkpoint.save(path, legacy, backend, model, old, 1)
            new = torch.optim.AdamW(model.parameters(), lr=1e-4, foreach=False, betas=(0.9, 0.95))
            with self.assertRaisesRegex(ValueError, "adam_beta2"):
                checkpoint.restore(path, cfg, backend, model, new)
            self.assertEqual(new.param_groups[0]["betas"], (0.9, 0.95))
            legacy["model_args"]["adam_beta2"] = 0.999
            self.assertEqual(checkpoint.restore(path, legacy, backend, model, old), 1)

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
