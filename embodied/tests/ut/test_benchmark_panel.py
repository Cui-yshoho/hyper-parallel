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

"""Offline checks for the panel publication gate."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import yaml

from benchmarks.training.metrics import summarize_repeats
from benchmarks.training.official_evidence import verified_capture
from benchmarks.training.panel import measure
from benchmarks.training.suite import CONFIGS


class TestPanel(unittest.TestCase):
    """Only expose pairs with a complete short run and validated independent repeats."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        plan = yaml.safe_load((CONFIGS / "native/cosmos3_edge.yaml").read_text())
        self.stage = self.root / "performance"
        self.stage.mkdir()
        (self.stage / "plan.json").write_text(json.dumps(plan))
        inventory = {"weights": "initial"}
        self.accuracy = self.root / "accuracy/accuracy.json"
        self.accuracy.parent.mkdir()
        gate = dict(model=plan["model"], backends=plan["implementations"], status="sampled_match",
                    observations=[dict(rank=0, step=i) for i in (1, 2)], steps=2, scope="independent_pipeline",
                    atol=0, rtol=0, inventory=inventory)
        self.accuracy.write_text(json.dumps(gate))
        comparison = {}
        for name in plan["implementations"]:
            config = dict(model=plan["model"], backend=name, devices=1, strategy="single", seed=42,
                          global_batch=1, micro=1, accumulation=1, steps=60)
            record = dict(rank=0, elapsed_s=10, global_samples=[1] * 50, peak_allocated_bytes=10,
                          peak_reserved_bytes=15, work=[dict(valid_frames=9)] * 50)
            repeats = [[record] for _ in range(3)]
            raw = dict(plan=plan, implementation=name, environment=dict(device="npu"),
                       effective_config=config, repeats=repeats)
            archive = self.stage / name / "archive/records.json"
            archive.parent.mkdir(parents=True)
            archive.write_text(json.dumps(raw))
            comparison[name] = dict(status="measured", inventory=inventory,
                                    statistics=summarize_repeats(plan, repeats)["statistics"])
        (self.stage / "comparison.json").write_text(json.dumps(comparison))

    def test_complete_pair(self):
        model, track, record = measure(self.root)
        self.assertEqual((model, track), ("cosmos3_edge", "native"))
        self.assertEqual(record["runs"]["worldtrainer"], [[10, 10]] * 3)

    def test_missing_step(self):
        gate = json.loads(self.accuracy.read_text())
        gate["observations"].pop()
        self.accuracy.write_text(json.dumps(gate))
        with self.assertRaisesRegex(ValueError, "accuracy"):
            measure(self.root)

    def test_trajectory_cannot_publish_sequential_timings(self) -> None:
        """Reject an independent timing without the checked Spatial window order."""
        gate = json.loads(self.accuracy.read_text())
        gate["trajectory"] = True
        self.accuracy.write_text(json.dumps(gate))
        with self.assertRaisesRegex(ValueError, "sampling mode"):
            measure(self.root)

    def test_changed_measurement(self):
        path = self.stage / "torch/archive/records.json"
        data = json.loads(path.read_text())
        data["repeats"][0][0]["elapsed_s"] = 20
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "Summary"):
            measure(self.root)

    def test_nano_requires_all_ranks(self):
        """Reject an incomplete eight-device record even if the summary says it matched."""
        plan = dict(model="cosmos3_nano", dataset="cosmos3_droid", stage="sft", seed=42,
                    implementations=["cosmos_step", "worldtrainer"], hardware=dict(device="npu", devices=8),
                    parallel=dict(strategy="fsdp2", data_parallel_size=8),
                    batch={"global": 8, "micro": 1, "accumulation": 1},
                    measurement=dict(mode="end_to_end_online", warmup=10, updates=50, repeats=3))
        (self.root / "plan.json").write_text(json.dumps(plan))
        gate = dict(scope="shared_executor", status="sampled_match", distinct_ranks=True, steps=2, atol=0, rtol=0,
                    environment=dict(deterministic=True))
        self.accuracy.write_text(json.dumps(gate))
        with self.assertRaises(FileNotFoundError):
            measure(self.root)

    def test_official_replay_requires_every_input_and_update(self) -> None:
        """Reject a swapped input or a mismatch outside the timed window."""
        capture = self.accuracy.parent
        for folder in ("candidate", "reference", "batches"):
            (capture / folder).mkdir()
        gate = dict(model="pi05", upstream="openpi", scope="shared_model_inputs", status="sampled_match",
                    steps=100, atol=0, rtol=0, commit="a" * 40)
        self.accuracy.write_text(json.dumps(gate))
        plan = yaml.safe_load((CONFIGS / "native/pi05.yaml").read_text())
        plan.update(implementations=["openpi", "torch"])
        plan["measurement"].update(warmup=0, updates=100, repeats=1)
        (capture / "plan.json").write_text(json.dumps(plan))
        initial = dict(values={"head": "start"}, frozen={"backbone": "fixed"})
        for side in ("candidate", "reference"):
            (capture / side / "initial.json").write_text(json.dumps(initial))
            final = dict(initial, values={"head": "end"})
            (capture / side / "checkpoint-100.json").write_text(json.dumps(final))
        fields = ("before", "grad", "after", "delta", "exp_avg", "exp_avg_sq")
        probes = {key: dict(sha256=key) for key in fields}
        draws = dict(noise=["n"], time=["t"])
        trace = capture / "reference/trace.jsonl"
        with (capture / "candidate/trace-0.jsonl").open("w") as left, trace.open("w") as right:
            for step in range(1, 101):
                metrics = dict(step=step, loss=0.5)
                print(json.dumps(dict(metrics=metrics, rng=dict(draws=draws), probes=probes)), file=left)
                print(json.dumps(dict(**metrics, draws=draws, probes=probes, errors=[])), file=right)
        _, timing, _ = verified_capture(capture)
        inputs = []
        for step in range(1, 61):
            data = str(step).encode()
            (capture / "batches" / f"{step}.pt").write_bytes(data)
            inputs.append(hashlib.sha256(data).hexdigest())
        end = {key: probes[key] for key in ("grad", "after", "exp_avg", "exp_avg_sq")}
        record = dict(rank=0, elapsed_s=25, global_samples=[1] * 50, peak_allocated_bytes=10,
                      peak_reserved_bytes=15)
        for side in ("reference", "worldtrainer"):
            for index in range(3):
                folder = self.root / side / str(index)
                folder.mkdir(parents=True)
                (folder / "initial.json").write_text(json.dumps(initial))
                result = dict(gate=gate, plan=timing, side=side, repeat=index, inputs=inputs,
                              losses=[0.5] * 60, probes=end, record=record)
                (folder / "result.json").write_text(json.dumps(result))
        model, track, item = measure(self.root)
        self.assertEqual((model, track, item["steps"]), ("pi05", "official", 100))
        (capture / "batches/60.pt").write_bytes(b"swapped")
        with self.assertRaisesRegex(ValueError, "replay mismatch"):
            measure(self.root)
        trace.write_text(trace.read_text().replace('"step": 100', '"step": 101'))
        with self.assertRaisesRegex(ValueError, "step 100"):
            verified_capture(capture)
