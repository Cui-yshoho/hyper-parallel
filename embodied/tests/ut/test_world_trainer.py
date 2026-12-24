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

"""Offline tests for the training CLI, data order, updates and restart."""

import json
import tempfile
import unittest
from pathlib import Path

import torch

from embodied.config import load_config
from embodied.distributed.torch import pack_gradients
from embodied.evaluation.errors import action_errors, video_errors
from embodied.evaluation.reload import reload_model
from embodied.train import run


class TestWorldTrainer(unittest.TestCase):
    """Exercise the public entry on CPU, without LeRobot, OpenWAM or Hyper."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def train(self, name, *options, resume=None):
        """Run an isolated synthetic job."""
        path = self.root / name
        cfg = load_config("smoke", [f"output_dir={path}", *options])
        run(cfg, resume)
        return path

    def test_replay(self):
        """A shuffled run crossing epoch boundaries replays exactly."""
        settings = ["training.shuffle=true", "training.micro_batch=10"]
        full = self.train("full", *settings)
        resumed = self.train("restored", *settings, resume=full / "step-2")
        for path in [full, resumed]:
            summary = json.loads((path / "summary.json").read_text())
            self.assertEqual(summary["steps"], 4)
            self.assertEqual(summary["status"], "completed")
        original = torch.load(full / "export/policy.pt", weights_only=True)
        restored = torch.load(resumed / "export/policy.pt", weights_only=True)
        initial = torch.load(full / "step-2/rank-0.pt", weights_only=True)["model"]
        for key in original:
            self.assertTrue(torch.equal(original[key], restored[key]))
            self.assertFalse(torch.equal(original[key], initial[key]))
        rows = [list(map(json.loads, (p / "metrics.jsonl").read_text().splitlines())) for p in (full, resumed)]
        self.assertEqual(len(rows[1]), 2)
        for a, b in zip(rows[0][2:], rows[1], strict=True):
            for key in ("loss", "grad_norm", "window_ids", "valid_action_elements"):
                self.assertEqual(a[key], b[key])

    def test_accumulation(self):
        """Two micro-batches with different valid counts match the concatenated batch."""
        first = self.train("accum", "training.steps=1")
        second = self.train("batch", "training.steps=1", "training.accumulation=1", "training.micro_batch=2")
        a, b = [torch.load(p / "export/policy.pt", weights_only=True) for p in (first, second)]
        for key in a:
            torch.testing.assert_close(a[key], b[key])
        rows = [json.loads((p / "metrics.jsonl").read_text()) for p in (first, second)]
        self.assertAlmostEqual(rows[0]["grad_norm"], rows[1]["grad_norm"], places=5)

    def test_invalid_overrides(self):
        """Do not silently coerce or ignore unsupported settings."""
        for opt in ("training.steps=false", "training.stpes=1", "distributed.strategy=ddp", "training.micro_batch=0"):
            with self.subTest(option=opt), self.assertRaises(ValueError):
                load_config("smoke", [opt])

    def test_missing_assets(self):
        """Report all missing assets before an optional model import."""
        output = self.root / "missing"
        cfg = load_config("groot_n17", [f"output_dir={output}", f"pretrained={self.root}/absent",
                                       f"data.path={self.root}/dataset"])
        with self.assertRaises(FileNotFoundError):
            run(cfg)
        report = json.loads((output / "summary.json").read_text())
        self.assertEqual(report["stage"], "assets")
        self.assertIn("data.path", report["error"])
        self.assertIn("pretrained", report["error"])

    def test_incompatible_resume_and_overwrite(self):
        """A failed attempt preserves the original run."""
        first = self.train("one", "training.steps=2")
        with self.assertRaises(FileExistsError):
            self.train("one")
        with self.assertRaisesRegex(ValueError, "Resume"):
            self.train("bad", "training.seed=17", resume=first / "step-2")
        self.assertEqual(json.loads((first / "summary.json").read_text())["status"], "completed")

    def test_pack_gradients(self):
        """Include uneven leading dimensions, a transposed tensor and an empty last chunk."""
        values = [torch.arange(12).view(4, 3).t(), torch.tensor([7]), torch.ones(5, 2, dtype=torch.int64)]
        for chunks in (2, 4):
            reference = torch._chunk_cat(values, dim=0, num_chunks=chunks)
            packed = torch.full_like(reference, -1)
            pack_gradients(values, chunks, packed)
            torch.testing.assert_close(reference, packed)

    def test_reload_and_probes(self):
        """Exported weights are trainable through a separately instantiated model."""
        path = self.train("short", "training.steps=1")
        policy = reload_model("smoke", path / "export")
        self.assertEqual(policy.weight.shape, (4, 8))
        summary = json.loads((path / "summary.json").read_text())
        self.assertIsNotNone(summary["checks"]["updated_probe"])

    def test_errors_exclude_padding_and_conditioning_frames(self):
        """Unsupervised coordinates have no score and invalid pixels are ignored."""
        actions = torch.tensor([[[2., 77.], [4., 99.]]])
        stats = action_errors(actions, torch.zeros_like(actions), torch.tensor([[[True, False], [True, False]]]))
        self.assertEqual(stats, {"counts": [2, 0], "mae": [3., None]})
        video = torch.ones(1, 2, 3, 4, 4)
        stats = video_errors(video, torch.zeros_like(video), torch.tensor([[False, True]]))
        self.assertEqual(stats, {"counts": [0, 1], "mae": [None, 1.]})
