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

"""Check official numerical conventions and reject incomplete trajectory records."""

import copy
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from embodied.config import load_config
from embodied.distributed.backend import Backend
from embodied.models.groot_n17.isaac import position_weights
from benchmarks.training.trajectory_check import compare_update, verify_states


class OfficialNumerics(unittest.TestCase):
    def test_compatibility_is_explicit(self):
        for model, field, choice in (("pi05", "loss_reduction", "openpi"), ("groot_n17", "numerics", "isaac")):
            self.assertEqual(load_config(model, [])["model_args"][field], "lerobot")
            options = [f"model_args.{field}={choice}"]
            self.assertEqual(load_config(model, options)["model_args"][field], choice)
            with self.assertRaises(ValueError):
                load_config(model, [f"model_args.{field}=wrong"])

    def test_clip_order(self):
        model = torch.nn.Linear(2, 3)
        for p in model.parameters():
            p.grad = torch.ones_like(p)
        model.clip_parameters = lambda: [model.bias, model.weight]
        with patch.object(torch.nn.utils, "clip_grad_norm_", return_value=torch.tensor(2.0)) as clip:
            self.assertEqual(Backend(dict(device="cpu", backend="torch")).clip(model, 1.0), 2.0)
            self.assertIs(clip.call_args.args[0][0], model.bias)
            self.assertIs(clip.call_args.args[0][1], model.weight)

    def test_merge_order(self):
        indices, weights = position_weights(torch.tensor([[2, 2, 4], [1, 2, 2]]), 5, 2)
        self.assertEqual(indices.shape, (20, 4))
        self.assertTrue(torch.equal(indices[:8], indices[8:16]))
        self.assertTrue(torch.allclose(weights.sum(-1), torch.ones(20)))
        grid = (torch.arange(25)[indices] * weights).sum(-1)
        self.assertTrue(torch.allclose(grid[:8], torch.tensor([0, 4/3, 20, 20 + 4/3, 8/3, 4, 20 + 8/3, 24])))
        self.assertEqual(grid[-4:].tolist(), [0, 4, 20, 24])

    @unittest.skipUnless(all(find_spec(k) for k in ("lerobot", "diffusers", "transformers", "cv2")),
                         "GR00T model and dataset dependencies required")
    def test_noise_scope(self):
        from embodied.models.groot_n17.model import GR00T

        actions = torch.zeros(2, 3)
        with patch.object(torch, "randn", wraps=torch.randn) as randn:
            GR00T.sample_noise(SimpleNamespace(isaac=True), actions)
            GR00T.sample_noise(SimpleNamespace(isaac=False), actions)
            randn.assert_called_once_with(actions.shape, device=actions.device, dtype=actions.dtype)

    def test_trajectory_requires_evidence(self):
        probes = {k: {"sha256": "digest"} for k in ("before", "grad", "after", "delta", "exp_avg", "exp_avg_sq")}
        probes.update(lr=["lr"], rates=[1e-4])
        left = dict(role="reference", metrics=dict(step=1, loss=0.1, grad_norm=1.), parameters=1,
                    sources=[dict(episode=1, frame=1)], work=dict(action_steps=50), inputs=dict(action="a"),
                    rng=dict(draws=dict(noise=["n"], time=["t"])), probes=probes)
        right = copy.deepcopy(dict(left, role="candidate"))
        report = dict(observations=[], differences=[])
        right["probes"]["grad"]["sha256"] = "other"
        compare_update(dict(model="pi05"), 1, left, right, report)
        self.assertEqual(report["differences"], [dict(step=1, reason="probes.grad differs")])
        right["metrics"]["loss"] = float("nan")
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            compare_update(dict(model="pi05"), 1, left, right, report)

    def test_frozen_checkpoint_and_holdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = dict(episode=11, frame=0)
            report = dict(steps=1, observations=[dict(parameters=1, rates=[0.01], sources=[source], signed_loss_delta=0.0)])
            schedule = dict(indices=[1], windows=[source], held=[
                dict(episode=i // 4, task=str(i // 4), index=i + 10) for i in range(40)])
            for side in ("reference", "candidate"):
                folder = root / side
                folder.mkdir()
                (folder / "schedule.json").write_text(json.dumps(schedule))
                (folder / "initial.json").write_text(json.dumps(dict(
                    trainable={"x": []}, values={"x": "a"}, frozen={"y": "c"})))
                (folder / "checkpoint-1.json").write_text(json.dumps(dict(values={"x": "b"}, frozen={"y": "c"})))
            verify_states(root, report)
            self.assertEqual(report["full_checkpoints"], [1])
            for side in ("reference", "candidate"):
                (root / side / "checkpoint-1.json").write_text(json.dumps(dict(values={"x": "b"}, frozen={"y": "d"})))
            with self.assertRaisesRegex(ValueError, "Invalid model state"):
                verify_states(root, report)
            for change in (dict(task="1"), dict(episode=1), dict(index=11), dict(index=1)):
                invalid = copy.deepcopy(schedule)
                invalid["held"][0].update(change)
                for side in ("reference", "candidate"):
                    (root / side / "schedule.json").write_text(json.dumps(invalid))
                with self.subTest(change=change), self.assertRaisesRegex(ValueError, "Invalid Spatial"):
                    verify_states(root, report)
            source["episode"] = 2
            for side in ("reference", "candidate"):
                (root / side / "schedule.json").write_text(json.dumps(schedule))
            with self.assertRaisesRegex(ValueError, "Invalid Spatial"):
                verify_states(root, report)

    def test_replay_rejects_incomplete_capture(self):
        from benchmarks.training.official import _compare

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "candidate").mkdir()
            (root / "plan.json").write_text(json.dumps(dict(
                implementations=["isaac", "torch"], model="groot_n17", measurement=dict(updates=100))))
            (root / "candidate/capture.json").write_text(json.dumps(dict(steps=99, scope="shared_model_inputs")))
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                _compare(root)
            self.assertFalse((root / "reference").exists())

    def test_initial_tensor_and_endpoint_digests(self):
        from benchmarks.training.official import _snapshot

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            candidate, reference = root / "candidate", root / "reference"
            candidate.mkdir()
            reference.mkdir()
            named = {"expert": torch.nn.Parameter(torch.ones(4)), "frozen": torch.zeros(2)}
            (candidate / "test.json").write_text(json.dumps(dict(values={}, frozen={})))
            with self.assertRaisesRegex(ValueError, "values"):
                _snapshot(root, reference, named, True, "test.json")
            (candidate / "test.json").write_bytes((reference / "test.json").read_bytes())
            _snapshot(root, reference, named, True, "test.json")
            named["frozen"][1] = 1.
            with self.assertRaisesRegex(ValueError, "frozen"):
                _snapshot(root, reference, named, True, "test.json")
