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

"""Positive controls and deliberate single faults for training evidence."""

import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from benchmarks.training.accuracy import _align_names, _full, verify_quantiles
from benchmarks.training.evidence import Inconclusive, WindowProof, digest, observe_draws
from benchmarks.training.native_trace import Trace
from embodied.data.trajectory import TrajectoryWindow


class TestIntegrity(unittest.TestCase):
    def test_skipped_timed_update(self):
        param = torch.nn.Parameter(torch.ones(1))
        optimizer = torch.optim.AdamW([param])
        param.grad = torch.ones_like(param)
        optimizer.step()
        proof = WindowProof({"measurement": {"warmup": 1, "updates": 2}})
        proof.boundary(1, optimizer)
        proof.work = [{"valid": 1}, {"valid": 2}]
        optimizer.step()
        with self.assertRaisesRegex(ValueError, "Adam update count"):
            proof.finish(optimizer, {})
        optimizer.step()
        proof.finish(optimizer, {})

    def test_sparse_and_unsampled(self):
        class Policy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(2048))
                self.fixed = torch.nn.Parameter(torch.ones(2048), requires_grad=False)

            def forward(self, inputs):
                return (self.weight * inputs).sum(), {}

        def run(fault):
            with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
                plan = dict(model="pi05", seed=42, hardware=dict(device="cpu"))
                trace = Trace(plan, Path(folder), stack)
                model = Policy()
                opt = torch.optim.AdamW(model.parameters(), lr=0.01)
                trace.attach(model, opt)
                trace.source(dict(episode_index=0, frame_index=0))
                x = torch.zeros(2048)
                x[1] = 1
                model(x)[0].backward()
                if fault == "grad":
                    model.weight.grad[1].neg_()
                opt.step()
                with torch.no_grad():
                    if fault == "frozen":
                        model.fixed[1] += 1
                    if fault == "nan":
                        model.weight[1] = float("nan")
                trace.finish()
                return json.loads((Path(folder) / "trace-0.jsonl").read_text())["probes"]

        ref = run(None)
        self.assertFalse(any(ref["weight"]["delta"]))
        other = {"alias": run(None)["weight"]}
        _align_names(ref, other)
        _full(ref, other, 1, 0, 0)
        changed = run("grad")
        with self.assertRaisesRegex(ValueError, "full tensor"):
            _full(ref, changed, 1, 0, 0)
        with self.assertRaises(Inconclusive):
            _full(ref, changed, 1, 1e-7, 0)
        with self.assertRaisesRegex(ValueError, "Frozen"):
            run("frozen")
        with self.assertRaises(FloatingPointError):
            run("nan")

    def test_draws(self):
        policy = SimpleNamespace(model=SimpleNamespace(sample_noise=torch.randn, sample_time=torch.rand))
        torch.manual_seed(10)
        with ExitStack() as stack:
            draws = observe_draws(stack, "pi05", policy)
            policy.model.sample_noise(8)
            policy.model.sample_time(2)
        torch.manual_seed(10)
        self.assertEqual(draws, dict(noise=[digest(torch.randn(8))], time=[digest(torch.rand(2))]))
        self.assertIs(policy.model.sample_noise, torch.randn)

    def test_normalization(self):
        with tempfile.TemporaryDirectory() as folder:
            meta = Path(folder) / "meta"
            meta.mkdir()
            files = [meta / "stats.json", meta / "pi05_stats.json"]
            stats = {k: dict(q01=[0], q99=[1]) for k in ("action", "observation.state")}
            for path in files:
                path.write_text(json.dumps(stats))
            verify_quantiles(files)
            stats["action"]["q01"] = [-1]
            files[1].write_text(json.dumps(stats))
            with self.assertRaisesRegex(Inconclusive, "action.q01"):
                verify_quantiles(files)

    def test_two_camera_window(self):
        window = TrajectoryWindow(action_steps=4, video_stride=2, camera_layout=["front", "wrist", None],
                                  height=6, width=6, output_dim=3, action_indices=[2, 0],
                                  stats_file="stats.npy", action_stats_key="a", state_stats_key="s",
                                  unchanged_dimensions=[])
        self.assertEqual(window.frame_offsets, {"action": [0, 1, 2, 3], "front": [0, 2, 4], "wrist": [0, 2, 4]})
        sample = {"action": torch.tensor([[0, 4], [1, 2], [3, 0], [3, 0]]),
                  "action_is_pad": torch.tensor([False, False, False, True]),
                  "observation.state": torch.tensor([1, 4]), "task": "  test  "}
        for name, base in (("front", 10), ("wrist", 80)):
            sample[name] = torch.stack([torch.full((3, 6, 6), base + t, dtype=torch.uint8) for t in (0, 2, 3)])
            sample[name + "_is_pad"] = torch.tensor([False, False, True])
        stats = (np.zeros(2, np.float32), np.array([2, 4], np.float32))
        row, = window._transform(sample, action_stats=stats, state_stats=stats)
        self.assertEqual(row["action"].tolist(), [[1, 0, -1], [0, 0, 0], [-1, 0, 1], [0, 0, 0]])
        self.assertEqual(row["action_mask"].tolist(), [[True, False, True]] * 3 + [[False] * 3])
        self.assertEqual(row["proprio"].tolist(), [[1, 0, 0]])
        self.assertEqual(row["video_mask"].tolist(), [True, True, False])
        for frame, front, wrist in zip(row["video"], [10, 12, 12], [80, 82, 82], strict=True):
            pixels = np.asarray(frame)
            self.assertTrue((pixels[:4] == front).all())
            self.assertTrue((pixels[4:, :3] == wrist).all())
            self.assertTrue((pixels[4:, 3:] == 0).all())
