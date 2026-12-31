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

"""Regression checks for the separately reported DrivingSDK timings."""

import json
import math
import re
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.training.drivingsdk import COMMITS, report
from benchmarks.training.panel import TEMPLATE


class TestDrivingPanel(unittest.TestCase):
    """Bind optional SDK runs to the exact pair they measured, including archived pairs."""

    def test_published_sdk_runs_match_their_own_baselines(self) -> None:
        """Keep the nine historical SDK comparisons accessible when new two-way data arrives."""
        html = TEMPLATE.read_text(encoding="utf-8")

        def table(name):
            return json.loads(re.search(rf"^const {name} = (.*?);$", html, re.MULTILINE | re.DOTALL).group(1))

        measured, driving = table("measured"), table("driving")
        video = {"cosmos3_reasoner_nano", "cosmos3_generator_edge"}
        self.assertLessEqual(set(driving), set(measured))
        self.assertEqual(set(driving), {"groot_n17", "pi05", "openwam_alpha", "fastwam", "cosmos3_edge",
                                        "cosmos3_nano", "cosmos3_reasoner_edge"} | video)
        for model in video:
            pair = measured[model]["reference"]
            self.assertEqual(pair["steps"], 100)
            self.assertEqual(set(pair["runs"]), {"reference", "worldtrainer"})
            for runs in pair["runs"].values():
                self.assertEqual(len(runs), 3)
                for elapsed, peak in runs:
                    self.assertTrue(0 < elapsed < math.inf and 0 < peak < math.inf)
        for model in driving:
            tracks = measured[model]
            with self.subTest(model=model):
                sdk = driving[model]
                key = sdk["track"]
                self.assertIn(key, ("official", "native", "reference"))
                if f"archive/{key}" in tracks:
                    key = f"archive/{key}"
                self.assertEqual(sdk["source"], tracks[key]["source"])
                self.assertEqual(sdk["baseline"], tracks[key]["runs"])
                self.assertEqual(len(sdk["runs"]), 3)
                for elapsed, peak in sdk["runs"]:
                    self.assertTrue(math.isfinite(elapsed) and elapsed > 0 and peak > 0)
                self.assertTrue(math.isfinite(sdk["max_abs"]) and sdk["max_abs"] >= 0)


class TestDrivingSDK(unittest.TestCase):
    """Check that real numerical drift stays visible and invalid workloads are rejected."""

    def setUp(self) -> None:
        """Build three paired replay records in a fresh temporary directory."""
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root)
        self.base, self.sdk = root / "base", root / "sdk"
        self.plan = {
            "implementations": ["openpi", "torch"],
            "model": "pi05",
            "dataset": "libero_spatial",
            "stage": "sft",
            "seed": 42,
            "batch": {"micro": 1, "accumulation": 1, "global": 1},
            "hardware": {"device": "npu", "devices": 1},
            "parallel": {"strategy": "single", "data_parallel_size": 1},
            "measurement": {"mode": "preloaded", "warmup": 10, "updates": 50, "repeats": 3},
        }
        for index in range(3):
            for directory in (self.base / "reference" / str(index), self.sdk / str(index)):
                directory.mkdir(parents=True)
                (directory / "initial.json").write_text('{"weights": "same"}', encoding="utf-8")
                sdk = self.sdk in directory.parents
                record = {
                    "rank": 0,
                    "elapsed_s": 10 + index,
                    "global_samples": [1] * 50,
                    "peak_allocated_bytes": 2048,
                    "peak_reserved_bytes": 4096,
                }
                data = {
                    "plan": self.plan,
                    "gate": {"upstream": "openpi"},
                    "inputs": list(range(60)),
                    "losses": [1.0] * 59 + [1.25 if sdk else 1.0],
                    "commit": COMMITS["openpi"],
                    "record": record,
                    "probes": {"after": "sdk" if sdk else "ref"},
                }
                (directory / "result.json").write_text(json.dumps(data), encoding="utf-8")

    def _compare(self):
        with patch.object(report, "measure", return_value=("pi05", "official", {"runs": {}})):
            return report.compare(self.base, self.sdk)

    def test_drift(self) -> None:
        """Feature: Training loss comparison
        Description: Change the last loss and optimizer probe in every repeat.
        Expectation: Report the first difference and its magnitude.
        """
        result = self._compare()
        self.assertEqual(result["first_diff"], 60)
        self.assertEqual(result["max_abs"], 0.25)
        self.assertFalse(result["probe_match"])
        self.assertEqual(result["runs"], [[10, 2048], [11, 2048], [12, 2048]])

    def test_invalid_evidence(self) -> None:
        """Feature: Replay evidence validation
        Description: Vary the input, revision, timing or repeated loss.
        Expectation: Reject every incompatible or incomplete run.
        """
        path = self.sdk / "1/result.json"
        original = json.loads(path.read_text(encoding="utf-8"))
        for field, value in (
            ("inputs", []),
            ("commit", "wrong"),
            ("losses", [1.0] * 60),
            ("losses", [float("nan")] * 60),
            ("record", dict(original["record"], elapsed_s=0)),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                path.write_text(json.dumps({**original, field: value}), encoding="utf-8")
                self._compare()

    def test_work(self) -> None:
        """Feature: Effective workload verification
        Description: Remove supervised windows or optimizer updates.
        Expectation: Accept the matching pair and reject mismatches.
        """
        state = {"start": 10, "end": 60, "active": 12, "changed": 11, "groups": 2}
        row = {"work": [{"frames": 9}] * 50, "optimizer": state}
        report._check_window(row, row)
        for other in (dict(row, work=[]), dict(row, optimizer=dict(state, changed=0))):
            with self.assertRaises(ValueError):
                report._check_window(row, other)
