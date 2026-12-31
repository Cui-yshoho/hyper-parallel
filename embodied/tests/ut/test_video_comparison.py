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

"""Exercise the per-step and publication gates for pure video and video QA training."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from benchmarks.training import generator, nano_reasoner, video_pair, video_report
from benchmarks.training.reasoner import NVIDIA, SDK_DIFF, WORLD_BASE
from embodied.config import load_config


class TestVideoComparison(unittest.TestCase):
    """Tiny fixtures keep the actual gradient, update and configuration checks enabled."""

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)

    def example(self, nano):
        task = nano_reasoner if nano else generator
        n = 8 if nano else 1
        controls = [f"training.steps={6 if nano else 1}", "training.shuffle=false"]
        if nano:
            controls.append("model_args.schedule_steps=6")
        cfg = load_config(task.MODEL, controls)
        env = dict(config=cfg, implementation="hf", run_id=17, device="npu", devices=n, deterministic=True,
                   torch="2.10", transformers="4.57.1", source=WORLD_BASE if nano else generator.DIFFUSERS,
                   assets={"meta.json": "data", "model.safetensors.index.json": "weights", "metadata.jsonl": "data",
                           "transformer/diffusion_pytorch_model.safetensors.index.json": "weights"})
        if not nano:
            env.update(diffusers=generator.DIFFUSERS, trainable="scope")
        (self.path / "manifest.json").write_text(json.dumps(env))
        row = dict(step=1, samples=[str(i) for i in range(n)], tokens=[180] * n, supervised=[2] * n,
                   input_sha256=["a" * 64] * n, loss=1., grad_norm=2., lr=5e-8 if nano else 1e-5,
                   seconds=1., peak_bytes=18)
        probes = torch.ones(n, 2, 1024 if nano else 2240)
        video_pair.record(self.path, None, row, probes)
        if nano:
            for i in range(1, 6):
                update = dict(row, step=i + 1, lr=1e-6 * (0.19 * i + 0.05),
                              samples=[str(i * n + j) for j in range(n)])
                video_pair.record(self.path, None, update, probes)
        return row, probes, env

    def test_nano_probe_covers_last_rank(self):
        """Changing a single value on rank 7 must invalidate the stored evidence."""
        _, probes, _ = self.example(True)
        video_report.read_run(self.path, nano_reasoner, "hf", 6, set())
        probes[-1, 1, -1] = 0
        torch.save(probes, self.path / "1.pt")
        with self.assertRaisesRegex(ValueError, "update_sha256"):
            video_report.read_run(self.path, nano_reasoner, "hf", 6, set())

    def test_generator_controls(self):
        """Reject reused measurements and unknown reference code."""
        _, _, env = self.example(False)
        seen = set()
        video_report.read_run(self.path, generator, "hf", 1, seen)
        with self.assertRaisesRegex(ValueError, "training controls"):
            video_report.read_run(self.path, generator, "hf", 1, seen)
        env["source"] = "unknown"
        (self.path / "manifest.json").write_text(json.dumps(env))
        with self.assertRaisesRegex(ValueError, "training controls"):
            video_report.read_run(self.path, generator, "hf", 1, set())

    def test_first_difference_stops_the_update_loop(self):
        """The check is synchronous, before the caller can start another update."""
        row, probes, _ = self.example(False)
        for key in video_pair.FIELDS:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                video_pair.record(self.path, [dict(row, **{key: None})], row, probes, rank=1)

    def test_repeats_match_the_accuracy_workload(self):
        """A different validation input should invalidate an otherwise consistent pair."""
        row, _, _ = self.example(False)

        def read(path, task, role, steps, seen):
            return {}, [dict(row, step=i + 1, samples=[str(i)]) for i in range(steps)]

        with patch.object(video_report, "read_run", side_effect=read):
            result = video_report.report(self.path, generator)
            self.assertEqual(result["runs"]["worldtrainer"], [[50., 18]] * 3)

        def changed(path, *args):
            env, rows = read(path, *args)
            if path.parent.name == "2":
                rows[-1]["input_sha256"] = ["b" * 64]
            return env, rows

        with patch.object(video_report, "read_run", side_effect=changed), self.assertRaisesRegex(ValueError, "Workload"):
            video_report.report(self.path, generator)

    def test_sdk_requires_verified_patch_and_workload(self):
        """The SDK can have different numerics but never different inputs, schedule or source."""
        row, probes, env = self.example(False)
        env.update(implementation="drivingsdk", source=dict(path="/sdk", commit=NVIDIA, diff_sha256=SDK_DIFF))
        manifest = self.path / "manifest.json"
        manifest.write_text(json.dumps(env))
        video_report.read_run(self.path, generator, "drivingsdk", 1, set())
        env["source"]["diff_sha256"] = "ab" * 32
        manifest.write_text(json.dumps(env))
        with self.assertRaisesRegex(ValueError, "training controls"):
            video_report.read_run(self.path, generator, "drivingsdk", 1, set())
        video_pair.record(self.path, [dict(row, loss=2.)], row, probes, rank=1, sdk=True)
        for key in (*video_report.WORK, "lr"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                video_pair.record(self.path, [dict(row, **{key: None})], row, probes, rank=1, sdk=True)

    def test_sdk_report_checks_all_repeats(self):
        """Keep the HF/WorldTrainer pair exact and measure SDK deltas in each schedule."""
        row, _, _ = self.example(False)

        def read(path, task, role, steps, seen):
            loss = (1.5 if steps == 60 else 0.75) if role == "drivingsdk" else 1.
            return {}, [dict(row, step=i + 1, samples=[str(i)], loss=loss) for i in range(steps)]

        with patch.object(video_report, "read_run", side_effect=read):
            result = video_report.report(self.path, generator, self.path)
        self.assertEqual(result["sdk"]["max_abs"], 0.5)
        self.assertEqual(result["sdk"]["first_diff"], 1)
        self.assertEqual(result["sdk_accuracy"]["mean_signed"], -0.25)
        self.assertEqual(result["sdk"]["runs"], [[50., 18]] * 3)
        self.assertEqual(set(result["runs"]), {"reference", "worldtrainer"})

        def changed(path, *args):
            env, rows = read(path, *args)
            if path.parent.name == "2" and path.name == "drivingsdk":
                rows[-1]["loss"] = 7.
            return env, rows

        with patch.object(video_report, "read_run", side_effect=changed), self.assertRaisesRegex(ValueError, "loss"):
            video_report.report(self.path, generator, self.path)

        panel = self.path / "panel.html"
        panel.write_text('const measured = {};\nconst driving = {};\n')
        video_report.publish(panel, generator.MODEL, "test", result)
        self.assertIn('"track": "reference"', panel.read_text())
        result.pop("sdk")
        video_report.publish(panel, generator.MODEL, "other", result)
        self.assertIn("const driving = {};", panel.read_text())
