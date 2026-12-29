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

"""Require complete trials and fixed validation panels before reporting policy outcomes."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks.training.curves import trend
from benchmarks.training.policy_report import add_to_panel, audit_curve, episodes, report


class TestPolicyReport(unittest.TestCase):
    """Reject partial training and incorrect policy pairings."""

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.final = self.root / "final"
        self.initial = self.root / "initial"
        self.panel = [dict(index=i, episode=i // 4, task=f"task-{i // 4}") for i in range(40)]
        spec = dict(model="pi05", steps=1000, global_batch=4, held_out=self.panel)
        (self.root / "spec.json").write_text(json.dumps(spec))
        rows = [dict(step=i, grad_norm=1, loss=1.0, source_windows=[dict(episode=j, frame=i) for j in range(10, 14)])
                for i in range(1, 1001)]
        (self.root / "training.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        values = [dict(**row, count=1, seed=100000 + row["index"], values={"loss": 1.0}) for row in self.panel]
        checks = [dict(step=i, loss=1.0) for i in range(0, 1001, 100)]
        (self.root / "validation.json").write_text(json.dumps([dict(**row, observations=values) for row in checks]))
        result = dict(steps=1000, training=trend([1.0] * 1000), validation=checks)
        (self.root / "result.json").write_text(json.dumps(result))
        for step, path in ((0, self.initial), (1000, self.final)):
            path.mkdir()
            export = self.root / f"step-{step}" / "export"
            export.mkdir(parents=True)
            protocol = dict(model="pi05", suite="libero_spatial", seed=42, episodes=10, settle_steps=10,
                            max_steps=280, horizon=10, export=str(export), gripper="binary_open_to_libero")
            for task in range(10):
                records = [dict(task=task, episode=i, seed=42 + i, initial=f"{task * 10 + i:064x}",
                                success=i < (2 if step else 1), steps=100) for i in range(10)]
                (path / f"task-{task}.json").write_text(json.dumps(dict(spec=protocol, records=records)))

    def test_multiple_resume_boundaries(self):
        spec_path = self.root / "spec.json"
        spec = json.loads(spec_path.read_text())
        spec.update(resume_steps=[250, 625], resumed_from="resume-625")
        spec_path.write_text(json.dumps(spec))
        with self.assertRaisesRegex(ValueError, "validation curve"):
            audit_curve(self.root)
        path = self.root / "validation.json"
        rows = json.loads(path.read_text())
        rows.extend([dict(rows[0], step=n) for n in spec["resume_steps"]])
        rows.sort(key=lambda r: r["step"])
        path.write_text(json.dumps(rows))
        path = self.root / "result.json"
        result = json.loads(path.read_text())
        result["validation"] = [dict(step=r["step"], loss=r["loss"]) for r in rows]
        path.write_text(json.dumps(result))
        self.assertEqual(audit_curve(self.root)["steps"], 1000)
        spec["resume_steps"].reverse()
        spec_path.write_text(json.dumps(spec))
        with self.assertRaisesRegex(ValueError, "resume boundary"):
            audit_curve(self.root)

    def test_complete(self):
        data = report(self.root, self.final, self.initial)
        self.assertEqual((data["gained"], data["lost"]), (10, 0))
        self.assertEqual(data["final"]["successes"], 20)
        self.assertEqual(data["initial"]["per_task"], [1] * 10)
        self.assertLess(data["final"]["ci95"][0], 0.2)
        self.assertGreater(data["final"]["ci95"][1], 0.2)

    def test_nano_frequencies_must_match(self):
        """Changing the network buffers must invalidate a versioned training report."""
        digest = {"inv_freq": "a" * 64, "_timestep_frequencies": "b" * 64}
        (self.root / "spec.json").write_text(json.dumps({"frequencies": digest}))
        export = self.root / "step-1000/export"
        manifest = export / "frequencies.json"
        for path in self.final.glob("task-*.json"):
            item = json.loads(path.read_text())
            item["spec"].update(model="cosmos3_nano", horizon=16, frequencies=digest)
            path.write_text(json.dumps(item))
        with patch("benchmarks.training.policy_report.audit_curve",
                   return_value=dict(model="cosmos3_nano", steps=1000)):
            with self.assertRaisesRegex(ValueError, "frequency records"):
                report(self.root, self.final)
            manifest.write_text(json.dumps(digest))
            self.assertEqual(report(self.root, self.final)["frequencies"], digest)
            manifest.write_text(json.dumps(dict(digest, inv_freq="c" * 64)))
            with self.assertRaisesRegex(ValueError, "frequency records"):
                report(self.root, self.final)

    def test_invalid_pairing(self):
        path = self.final / "task-2.json"
        data = json.loads(path.read_text())
        data["records"][0]["initial"] = "f" * 64
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            report(self.root, self.final, self.initial)
        data["records"].pop()
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            episodes(self.final, "pi05")

    def test_repeat_and_wrong_horizon(self):
        path = self.root / "training.jsonl"
        path.write_text(path.read_text().replace('"frame": 2}', '"frame": 1}', 1))
        with self.assertRaisesRegex(ValueError, "training windows"):
            audit_curve(self.root)
        path = self.initial / "task-0.json"
        data = json.loads(path.read_text())
        data["spec"]["horizon"] = 32
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "horizon"):
            episodes(self.initial, "pi05")

    def test_add_to_panel(self):
        path = self.root / "panel.html"
        path.write_text('const policies = {"other": 1};\nconst extra = {};\n')
        data = report(self.root, self.final)
        add_to_panel(path, data)
        add_to_panel(path, data)
        body = path.read_text().removeprefix("const policies = ").removesuffix(";\nconst extra = {};\n")
        self.assertEqual(json.loads(body), {"other": 1, "pi05": data})

    def test_wrong_noise_and_overlap(self):
        path = self.root / "validation.json"
        data = json.loads(path.read_text())
        data[2]["observations"][3]["seed"] += 1
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "seed"):
            audit_curve(self.root)
        path = self.root / "training.jsonl"
        path.write_text(path.read_text().replace('"episode": 12', '"episode": 3', 1))
        with self.assertRaisesRegex(ValueError, "training windows"):
            audit_curve(self.root)
