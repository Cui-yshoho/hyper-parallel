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

"""Regression tests for precision comparisons and the four packaged plans."""

import copy
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from benchmarks.training import suite
from benchmarks.training.accuracy import compare, compare_step, main
from benchmarks.training.capture import _sample, fingerprint
from benchmarks.training.metrics import validate_plan
from benchmarks.training.runner import support
from embodied.config import load_config

CONFIGS = Path(__file__).resolve().parents[2] / "benchmarks/training/configs"


class TestAccuracy(unittest.TestCase):
    """Exercise full CPU reruns and inject errors that must not be masked by matching loss."""

    def test_four_models(self) -> None:
        """Allow only model and dataset to differ between packaged comparison plans."""
        common = None
        for name in ("groot", "pi05", "openwam_alpha", "fastwam", "cosmos3_edge"):
            plan = yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())
            validate_plan(plan)
            self.assertEqual(plan["implementations"], ["torch", "hyper"])
            for backend in plan["implementations"]:
                support(plan, backend)
            self.assertEqual(load_config(plan["model"], [])["model"], plan["model"])
            plan.pop("model")
            plan.pop("dataset")
            if common is not None:
                self.assertEqual(plan, common)
            common = plan

    def test_suite_skips_failed_model(self) -> None:
        """A mismatch must leave timing blank but not suppress later models."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "results"
            argv = ["suite", "--models", "groot", "pi05", "--output", str(root)]
            outcomes = [{"status": "mismatch", "reason": "rank 0, step 1: loss"},
                        {"status": "sampled_match"},
                        {name: {"status": "measured"} for name in ("lerobot", "torch")}]
            with patch.object(sys, "argv", argv), patch.object(suite, "_run", side_effect=outcomes) as launch:
                with self.assertRaises(SystemExit):
                    suite.main()
            self.assertEqual([call.args[0] for call in launch.call_args_list], ["accuracy", "accuracy", "runner"])
            with (root / "results.csv").open(encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 4)
            self.assertEqual(rows[0]["performance"], "not_run")
            self.assertEqual(rows[0]["samples_per_s_median"], "")
            self.assertEqual(rows[-1]["performance"], "measured")

    def test_spatial_suite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "suite"
            argv = ["suite", "--output", str(root), "--device", "npu", "--models", "fastwam",
                    "--spatial", "--loader", "{num_workers: 2}", "--resident-encoders", "text_encoder"]
            outcomes = [dict(status="sampled_match", observations=[dict(rank=0, step=1, reference_loss=.5)]),
                        {name: {"status": "measured"} for name in ("fastwam", "torch")}]
            with patch.object(sys, "argv", argv), patch.object(suite, "_run", side_effect=outcomes) as launch:
                suite.main()
            accuracy, timing = launch.call_args_list
            self.assertIn("--trajectory", accuracy.args[3])
            self.assertIn("100", accuracy.args[3])
            self.assertIn("--spatial", timing.args[3])
            plan = yaml.safe_load(accuracy.args[1].read_text())
            self.assertEqual(plan["resident_encoders"], ["text_encoder"])
            self.assertEqual(plan["loader"], dict(num_workers=2))

    def test_snapshot(self) -> None:
        """Small CPU shards need independent storage before the optimizer mutates them."""
        param = torch.ones(4)
        snapshot = _sample(param)
        param.add_(1)
        self.assertEqual(snapshot.tolist(), [1.0] * 4)
        self.assertNotEqual(fingerprint(torch.ones(4)), fingerprint(torch.ones(4, dtype=torch.bfloat16)))

    def test_diagnostic(self) -> None:
        """Check rank evidence, warmup exclusion, numerical tolerance and missing observations."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "trace"
            argv = ["accuracy", str(CONFIGS / "smoke.yaml"), "--output", str(root)]
            with patch.object(sys, "argv", argv):
                main()
            report = json.loads((root / "accuracy.json").read_text())
            self.assertEqual(report["status"], "sampled_match")
            self.assertEqual(len(report["observations"]), 2)
            self.assertFalse(report["quality_verified"])
            path = root / "candidate/trace-0.jsonl"
            traces = path.read_text().splitlines()
            ref = json.loads(traces[0])
            self.assertTrue(any(ref["probes"]["bias"]["delta"]))
            ranked = copy.deepcopy(ref)
            ranked["metrics"]["data_by_rank"] = [dict(rank=0, dataset_read_host_ms=1.0,
                                                      batch_prepare_host_ms=2.0, async_h2d_bytes=128)]
            other = copy.deepcopy(ranked)
            other["metrics"]["data_by_rank"][0].update(dataset_read_host_ms=0.5, conditioning_host_ms=3.0)
            compare_step(ranked, other, 0, 0)
            for key in ("async_h2d_bytes", "rank"):
                other = copy.deepcopy(ranked)
                other["metrics"]["data_by_rank"][0][key] += 1
                with self.assertRaisesRegex(ValueError, key):
                    compare_step(ranked, other, 0, 0)
            for group in ("grad", "delta", "initial"):
                other = copy.deepcopy(ref)
                other["probes"]["weight"][group][0] += 0.01
                with self.assertRaisesRegex(ValueError, group):
                    compare_step(ref, other, 0, 0)
            other = copy.deepcopy(ref)
            other["probes"]["bias"]["moments"]["exp_avg"][0] += 1.0
            with self.assertRaisesRegex(ValueError, "exp_avg"):
                compare_step(ref, other, 0, 0)
            other = copy.deepcopy(ref)
            other["metrics"]["loss"] += 1e-6
            compare_step(ref, other, 1e-5, 0)
            with self.assertRaisesRegex(ValueError, "loss"):
                compare_step(ref, other, 0, 0)
            other["batches"][0]["inputs"]["mask"]["sha256"] = "wrong"
            with self.assertRaisesRegex(ValueError, "mask"):
                compare_step(ref, other, 1, 1)
            path.write_text(traces[0] + "\n")
            plan = json.loads((root / "plan.json").read_text())
            with self.assertRaisesRegex(ValueError, "rank 0, step 2"):
                compare(plan, root, ["torch", "torch"], 0, 0)
