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

"""CPU-only checks for training window measurement and archival."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import yaml

from benchmarks.training.metrics import measure_rank, summarize_repeats, summarize_window, validate_plan
from benchmarks.training.report import archive


class TestTrainingBenchmark(unittest.TestCase):
    """Exercise timing and accounting with synthetic records."""

    def setUp(self) -> None:
        config = Path(__file__).resolve().parents[2] / "benchmarks/training/configs/groot.yaml"
        self.plan = yaml.safe_load(config.read_text(encoding="utf-8"))
        self.plan["measurement"].update(warmup=1, updates=2)
        self.records = [
            dict(rank=0, elapsed_s=1, global_samples=[2, 2], peak_allocated_bytes=8, peak_reserved_bytes=9),
            dict(rank=1, elapsed_s=2, global_samples=[2, 2], peak_allocated_bytes=7, peak_reserved_bytes=10),
        ]

    def test_batch_uses_only_data_parallel_replicas(self) -> None:
        """Non-data-parallel ranks must not inflate sample counts."""
        self.plan["hardware"]["devices"] = 8
        self.plan["batch"].update({"accumulation": 3, "global": 6})
        validate_plan(self.plan)
        self.plan["batch"]["global"] = 24
        with self.assertRaisesRegex(ValueError, "global batch"):
            validate_plan(self.plan)

    def test_invalid_windows(self) -> None:
        """Reject negative warmup, missing updates and boolean counts."""
        for key, value in (("warmup", -1), ("updates", 0), ("repeats", True), ("mode", "unknown")):
            with self.subTest(key=key), patch.dict(self.plan["measurement"], {key: value}):
                with self.assertRaises(ValueError):
                    validate_plan(self.plan)

    def test_window_boundaries(self) -> None:
        """Only measured updates and the final synchronization are timed."""
        events = []
        clock = Mock(side_effect=[5, 7])
        timer = Mock(side_effect=lambda: events.append("time") or clock())
        with patch("benchmarks.training.metrics.time.perf_counter", timer):
            record = measure_rank(self.plan, 1, lambda: events.append("step") or 2,
                                  lambda: events.append("sync"), lambda: events.append("barrier"),
                                  lambda: events.append("reset"), lambda: (7, 10))
        self.assertEqual(events, ["step", "sync", "reset", "barrier", "time", "step", "step", "sync", "time"])
        self.assertEqual(record, self.records[1])

    def test_slowest_window(self) -> None:
        """Count global samples once and reduce each memory metric separately."""
        result = summarize_window(self.plan, self.records[::-1])
        self.assertEqual(result["samples_per_s"], 2)
        self.assertEqual(result["samples_per_s_per_device"], 1)
        self.assertEqual(result["peak_allocated_bytes"], 8)
        self.assertEqual(result["peak_reserved_bytes"], 10)

    def test_bad_records(self) -> None:
        """Reject missing ranks, invalid times and wrong training volume."""
        for records in (self.records[:1], self.records[:1] * 2):
            with self.assertRaises(ValueError):
                summarize_window(self.plan, records)
        for change in (dict(elapsed_s=float("nan")), dict(elapsed_s=0), dict(global_samples=[2]),
                       dict(global_samples=[2, 1]), dict(peak_allocated_bytes=-1)):
            with self.subTest(change=change), patch.dict(self.records[0], change):
                with self.assertRaises(ValueError):
                    summarize_window(self.plan, self.records)

    def test_repeats(self) -> None:
        """Retain the range and reject incomplete repeats."""
        runs = [[self.records[0], dict(self.records[1], elapsed_s=t)] for t in (4, 1, 2)]
        stats = summarize_repeats(self.plan, runs)["statistics"]
        self.assertEqual(stats["samples_per_s"], dict(minimum=1, median=2, maximum=4))
        with self.assertRaises(ValueError):
            summarize_repeats(self.plan, runs[:-1])

    def test_archive(self) -> None:
        """Preserve inputs, refuse collisions and never infer quality from timing."""
        for record in self.records:
            record.update(optimizer=dict(start=1, end=3, active=1, groups=1, changed=1),
                          work=[dict(valid_action_elements=2)] * 2)
        source = yaml.safe_dump(self.plan)
        payload = dict(plan=self.plan, implementation="torch", environment={"device": "npu"},
                       assets={"weights": "fixture"}, effective_config=dict(
                           model="groot_n17", backend="torch", devices=2, strategy="fsdp2",
                           global_batch=2, micro=1, accumulation=1, steps=3, seed=42),
                       command="fixture", repeats=[self.records] * 3)
        raw = json.dumps(payload)
        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / "run"
            with self.assertRaisesRegex(ValueError, "differs"):
                archive(source, json.dumps(dict(payload, plan={})), output)
            for field, wrong in (("backend", "hyper"), ("global_batch", 8), ("devices", 1),
                                 ("strategy", "ddp"), ("steps", 2), ("seed", 0), ("micro", True)):
                with self.subTest(field=field), patch.dict(payload["effective_config"], {field: wrong}):
                    with self.assertRaisesRegex(ValueError, field):
                        archive(source, json.dumps(payload), output)
            with self.assertRaisesRegex(ValueError, "device"):
                archive(source, json.dumps(dict(payload, environment={"device": "cpu"})), output)
            self.assertFalse(output.exists())
            archive(source, raw, output)
            self.assertFalse(json.loads((output / "summary.json").read_text())["quality_verified"])
            self.assertEqual((output / "records.json").read_text(), raw)
            with self.assertRaises(FileExistsError):
                archive(source, raw, output)
