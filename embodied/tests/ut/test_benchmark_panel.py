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
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from benchmarks.training.metrics import summarize_repeats
from benchmarks.training.official_evidence import verified_capture
from benchmarks.training.panel import main, measure
from benchmarks.training.suite import CONFIGS


class TestPanel(unittest.TestCase):
    """Only expose pairs with a complete short run and validated independent repeats."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        plan = yaml.safe_load((CONFIGS / "native/openwam_alpha.yaml").read_text())
        self.stage = self.root / "performance"
        self.stage.mkdir()
        (self.stage / "plan.json").write_text(json.dumps(plan))
        self.accuracy = self.root / "accuracy/accuracy.json"
        self.accuracy.parent.mkdir()
        env = dict(device="npu", deterministic=True)
        inventory = {"weights": dict(size=42, mtime_ns=1)}
        diagnostic = dict(plan, measurement=dict(plan["measurement"], updates=100, warmup=0, repeats=1))
        (self.accuracy.parent / "plan.json").write_text(json.dumps(diagnostic))
        held = [dict(episode=i // 4, task=str(i // 4), index=100 + i) for i in range(40)]
        windows = [dict(episode=11, frame=i) for i in range(100)]

        def schedule(n):
            return json.dumps(dict(indices=list(range(n)), windows=windows[:n], held=held)).encode()

        comparison = {}
        for name, role in zip(plan["implementations"], ("reference", "candidate")):
            config = dict(model=plan["model"], backend=name, devices=1, strategy="single", seed=42,
                          global_batch=1, micro=1, accumulation=1, steps=100, lr_mode="controlled")
            folder = self.accuracy.parent / role
            folder.mkdir()
            raw = dict(environment=env, effective_config=config, insufficient=None,
                       inventory={"weights": dict(**inventory["weights"], sha256="a" * 64)},
                       record=dict(rank=0, steps=100, scope="independent_pipeline"))
            (folder / "rank-0.json").write_text(json.dumps(raw))
            (folder / "schedule.json").write_bytes(schedule(100))
            (folder / "initial.json").write_text(json.dumps(dict(trainable={"p": 1}, values={"p": "a"}, frozen={})))
            (folder / "checkpoint-100.json").write_text(json.dumps(dict(values={"p": "b"}, frozen={})))
            work = dict(valid_frames=9, valid_action_elements=32)
            probes = {key: dict(sha256="a" * 64) for key in
                      ("before", "after", "grad", "delta", "exp_avg", "exp_avg_sq")}
            probes.update(rates=[0.01], lr=["lr"])
            with (folder / "trace-0.jsonl").open("w") as stream:
                for i, source in enumerate(windows, 1):
                    row = dict(role=role, parameters=1, sources=[source], probes=probes, work=work,
                               rng=dict(draws=dict(noise=[1, 2], time=[1, 2])), inputs=dict(sample=1, model=1),
                               metrics=dict(step=i, loss=1., grad_norm=1., loss_action=.5, loss_video=.5))
                    print(json.dumps(row), file=stream)
            config.update(steps=60, spatial_schedule_sha256=hashlib.sha256(schedule(60)).hexdigest())
            for i in range(3):
                directory = self.stage / name / str(i)
                directory.mkdir(parents=True)
                (directory / "schedule.json").write_bytes(schedule(60))
                with (directory / "metrics.jsonl").open("w") as stream:
                    for j in range(1, 61):
                        print(json.dumps(dict(step=j, loss=1.)), file=stream)
            record = dict(rank=0, elapsed_s=10, global_samples=[1] * 50, peak_allocated_bytes=10,
                          peak_reserved_bytes=15, work=[work] * 50,
                          optimizer=dict(start=10, end=60, active=1, changed=1, groups=1))
            repeats = [[record] for _ in range(3)]
            raw = dict(plan=plan, implementation=name, environment=env, inventory=inventory,
                       effective_config=config, repeats=repeats)
            archive = self.stage / name / "archive/records.json"
            archive.parent.mkdir(parents=True)
            archive.write_text(json.dumps(raw))
            comparison[name] = dict(status="measured", inventory=inventory, effective_config=config,
                                    statistics=summarize_repeats(plan, repeats)["statistics"])
        (self.stage / "comparison.json").write_text(json.dumps(comparison))
        from benchmarks.training.trajectory_check import verify

        self.accuracy.write_text(json.dumps(verify(self.accuracy.parent)))

    def test_invalid_archives(self):
        path = self.stage / "torch/archive/records.json"
        raw = path.read_text()
        for field in ("changed", "inventory", "work"):
            data = json.loads(raw)
            if field == "inventory":
                data[field] = {"other": 1}
            elif field == "work":
                data["repeats"][0][0]["work"][0]["valid_frames"] = 0
            else:
                data["repeats"][1][0]["optimizer"][field] = 0
            path.write_text(json.dumps(data))
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    measure(self.root)

    def test_loader_and_residency(self):
        from embodied.config import resolve_loader

        settings = dict(loader={"num_workers": 2}, resident_encoders=["text_encoder"])
        cfg = dict(settings, loader=resolve_loader(settings["loader"], "npu"))
        for name in ("performance/plan.json", "accuracy/plan.json", "accuracy/candidate/rank-0.json",
                     "performance/torch/archive/records.json", "performance/openwam/archive/records.json",
                     "performance/comparison.json"):
            path = self.root / name
            obj = json.loads(path.read_text())
            if name.endswith("plan.json"):
                obj.update(settings)
            elif name.endswith("comparison.json"):
                obj["torch"]["effective_config"].update(cfg)
            else:
                if "plan" in obj:
                    obj["plan"].update(settings)
                if "openwam" not in name:
                    obj["effective_config"].update(cfg)
            path.write_text(json.dumps(obj))
        self.assertEqual(measure(self.root)[2]["tuning"], settings)
        path = self.root / "accuracy/plan.json"
        data = json.loads(path.read_text())
        del data["loader"]
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "plans differ"):
            measure(self.root)

    def test_smoke_not_publishable(self):
        gate = json.loads(self.accuracy.read_text())
        gate.update(steps=2, observations=gate["observations"][:2])
        self.accuracy.write_text(json.dumps(gate))
        with self.assertRaisesRegex(ValueError, "accuracy"):
            measure(self.root)

    def test_complete_pair(self):
        model, track, record = measure(self.root)
        self.assertEqual((model, track), ("openwam_alpha", "native"))
        self.assertEqual(record["runs"]["worldtrainer"], [[10, 10]] * 3)

    def test_merge_native_variant(self) -> None:
        """Keep earlier runs separate, including the baseline that DrivingSDK references."""
        output = self.root / "panel.html"
        argv = ["panel", str(self.root), "--source", "new", "--output", str(output), "--merge",
                "--variant", "text + loader"]
        with patch("sys.argv", argv):
            main()
        match = re.search(r"^const measured = (.*?);$", output.read_text(), re.MULTILINE | re.DOTALL)
        tracks = json.loads(match.group(1))["openwam_alpha"]
        self.assertIn("native", tracks)
        self.assertNotEqual(tracks["native"]["source"], "new")
        self.assertEqual(tracks["native/text + loader"], dict(source="new", **measure(self.root)[2]))

    def test_missing_step(self):
        gate = json.loads(self.accuracy.read_text())
        gate["observations"].pop()
        self.accuracy.write_text(json.dumps(gate))
        with self.assertRaisesRegex(ValueError, "accuracy"):
            measure(self.root)

    def test_trajectory_cannot_publish_sequential_timings(self) -> None:
        """Reject an independent timing without the checked Spatial window order."""
        gate = json.loads(self.accuracy.read_text())
        gate["trajectory"] = False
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
        gate = dict(scope="shared_executor", status="sampled_match", distinct_ranks=True, steps=100, atol=0, rtol=0,
                    environment=dict(deterministic=True))
        self.accuracy.write_text(json.dumps(gate))
        with self.assertRaises(FileNotFoundError):
            measure(self.root)

    def test_official_replay_requires_every_input_and_update(self) -> None:
        """Reject a swapped input or a mismatch outside the timed window."""
        capture = self.accuracy.parent
        for folder in ("candidate", "reference", "batches"):
            (capture / folder).mkdir(exist_ok=True)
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
