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

"""CPU coverage of the Fast-WAM public exercise, including the real comparison and archive paths."""

import copy
import hashlib
import json
import sys
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from benchmarks.infra import fastwam
from benchmarks.training import accuracy, runner, suite
from benchmarks.training.fastwam_gate import LIMITS, check_metrics
from benchmarks.training.trajectory_check import compare_update
from benchmarks.training.native_trace import upstream, world_trace


def trace(step, role):
    inputs = dict(prompt=["move"], sample={"frame": step}, encoded={"mask": [True]})
    probe = dict(sha256="a", shape=[4], dtype="torch.float32")
    probes = {k: probe.copy() for k in ("before", "grad", "after", "delta", "exp_avg", "exp_avg_sq")}
    probes.update(lr={"shape": [1]}, rates=[1e-4])
    probes["after"]["sha256"] = role
    return dict(role=role, metrics=dict(loss=1., loss_action=0.6, loss_video=0.4, grad_norm=1., step=step),
                pre_clip_norm=3., inputs=inputs, sources=[dict(episode=1, frame=step)],
                work=dict(valid_action_steps=32, valid_frames=9), parameters=1, probes=probes,
                rng=dict(draws=dict(time=[1, 2], noise=[3, 4])))


def worker(python, name, root, folder, count, timeout, diagnostic=False, **kwargs):
    """Replace only hardware execution. Feed actual report validators distinct reference/candidate hashes."""
    plan = fastwam.read(root / "plan.json")
    steps = plan["measurement"]["warmup"] + plan["measurement"]["updates"]
    rows = [trace(i + 1, folder.name) for i in range(steps)]
    config = dict(model="fastwam", backend=name, devices=1, strategy="single", seed=42,
                  global_batch=1, micro=1, accumulation=1, steps=steps, optimizer_groups=[{"lr": 1e-4}])
    data = dict(effective_config=config, inventory={"weights": dict(size=3, mtime_ns=1)},
                environment=dict(device="npu"), assets=dict(model="fastwam"), insufficient=None)
    schedule = dict(indices=list(range(steps)), windows=[r["sources"][0] for r in rows],
                    held=[dict(task=str(i // 4), episode=20 + i // 4, index=200 + i) for i in range(40)])
    raw = json.dumps(schedule)
    (folder / "schedule.json").write_text(raw)
    if diagnostic:
        data["record"] = dict(rank=0, steps=steps, scope="independent_pipeline")
        (folder / "initial.json").write_text(json.dumps(dict(trainable=["p"], values={"p": "a"}, frozen={})))
        state = dict(values={"p": folder.name}, frozen={})
        (folder / f"checkpoint-{steps}.json").write_text(json.dumps(state))
        if name == "torch":
            rows[-1]["metrics"]["loss_video"] = 0.401
        (folder / "trace-0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        if kwargs.get("progress"):
            kwargs["progress"]()
    else:
        config["spatial_schedule_sha256"] = hashlib.sha256(raw.encode()).hexdigest()
        data["record"] = dict(rank=0, global_samples=[1] * 50, elapsed_s=50 + int(folder.name),
                              peak_allocated_bytes=1024, peak_reserved_bytes=2048,
                              optimizer=dict(start=10, end=60, active=1, groups=1, changed=1),
                              work=[r["work"] for r in rows[10:]])
        (folder / "metrics.jsonl").write_text("".join(
            json.dumps(dict(r["metrics"], source_windows=r["sources"])) + "\n" for r in rows))
    (folder / "rank-0.json").write_text(json.dumps(data))
    return "cpu fixture"


class TestFastWAMInfra(unittest.TestCase):
    def test_strict_boundaries(self):
        base = dict.fromkeys(LIMITS, 1.)
        for field, limit in LIMITS.items():
            for value, expected in [(1 + limit / 2, True), (1 + limit, False), (round(1 - limit, 3), False)]:
                self.assertEqual(check_metrics(base, {**base, field: value})[field]["passed"], expected)
            for invalid in (float("nan"), float("inf"), True, -1):
                with self.assertRaises(ValueError):
                    check_metrics(base, {**base, field: invalid})
        zeros = dict.fromkeys(LIMITS, 0.)
        self.assertTrue(check_metrics(zeros, zeros)["loss"]["passed"])
        self.assertFalse(check_metrics(zeros, base)["loss"]["passed"])

    def test_branch_and_evidence(self):
        left, right = trace(1, "reference"), trace(1, "candidate")
        strict = dict(observations=[], differences=[])
        compare_update({"model": "fastwam"}, 1, left, right, strict)
        self.assertTrue(strict["differences"])
        for change in [lambda r: r["metrics"].update(loss_action=0.7),
                       lambda r: r.update(pre_clip_norm=4.),
                       lambda r: r["inputs"].update(prompt=["other"]),
                       lambda r: r["inputs"]["encoded"].update(mask=[False]),
                       lambda r: r["work"].update(valid_frames=8),
                       lambda r: r["rng"]["draws"].update(time=[2, 1]),
                       lambda r: r["probes"].update(rates=[0.1])]:
            mutated = copy.deepcopy(right)
            change(mutated)
            report = dict(fastwam_self_test=True, observations=[], differences=[])
            compare_update({"model": "fastwam"}, 1, left, mutated, report)
            self.assertTrue(report["differences"])

    def test_pre_clip_capture(self):
        class Accelerator:
            def prepare(self, *args):
                return args

            def clip_grad_norm_(self, params, limit):
                return torch.nn.utils.clip_grad_norm_(params, limit)

        class Policy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.mot = torch.nn.Linear(1, 1, bias=False)
                self.proprio_encoder = torch.nn.Identity()

            def encode_prompt(self, prompt):
                return prompt

            def build_inputs(self, sample):
                return sample

            def training_loss(self, sample):
                self.encode_prompt(["move"])
                self.build_inputs(sample)
                loss = self.mot(torch.tensor([[4.]])).sum()
                return loss, dict(loss_video=loss, loss_action=loss)

            def forward(self, sample):
                return self.training_loss(sample)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = yaml.safe_load(fastwam.CONFIG.read_text())
            plan["hardware"]["device"] = "cpu"
            plan["measurement"]["updates"] = 1
            source = dict(episode=1, frame=0)
            (root / "schedule.json").write_text(json.dumps(dict(windows=[source])))
            model = Policy()
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
            sample = dict(video=torch.ones(1), proprio=torch.ones(1), action=torch.ones(1),
                          action_is_pad=torch.tensor([False]), image_is_pad=torch.tensor([False]))

            def update():
                optimizer.zero_grad()
                model(sample)[0].backward()
                norm = Accelerator().clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                return dict(grad_norm=float(norm), source_windows=[source])

            with upstream(plan, root, Accelerator, trajectory=True) as observer:
                observer.attach(model, optimizer)
                observer.sources = [source]
                update()
                observer.finish()
            row = fastwam.read(root / "trace-0.jsonl")
            self.assertEqual(row["pre_clip_norm"], 4.)
            self.assertLessEqual(row["metrics"]["grad_norm"], 1.)
            self.assertEqual(row["inputs"]["prompt"], ["move"])
            (root / "trace-0.jsonl").unlink()
            trainer = SimpleNamespace(model=model, recipe=SimpleNamespace(policy=model),
                                      optimizer=torch.optim.AdamW(model.parameters()), update=update)
            optimizer = trainer.optimizer
            world_trace(trainer, plan, root, trajectory=True)
            self.assertEqual(fastwam.read(root / "trace-0.jsonl")["pre_clip_norm"], 4.)

    def test_no_timing_on_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner, "_run") as timer, \
                patch.object(suite, "_run", return_value={"status": "mismatch", "reason": "bad loss"}):
            root = Path(tmp) / "result"
            with patch.object(sys, "argv", ["test", "baseline", "--output", str(root)]):
                with self.assertRaises(SystemExit):
                    fastwam.main()
            timer.assert_not_called()
            self.assertEqual(fastwam.read(root / "result.json")["reason"], "bad loss")

    def test_workflow(self):
        def launch(module, plan, output, flags, filename):
            with patch.object(sys, "argv", [module, str(plan), "--output", str(output), *flags]):
                accuracy.main()
            return fastwam.read(output / filename)

        with tempfile.TemporaryDirectory() as tmp, patch.object(suite, "_run", launch), \
                patch.object(accuracy, "launch_worker", worker), patch.object(runner, "launch_worker", worker):
            base = Path(tmp) / "baseline"
            for mode in ("quick", "check", "baseline", "full"):
                root = Path(tmp) / mode
                argv = ["fastwam", mode, "--output", str(root)]
                if mode == "full":
                    argv.extend(["--baseline", str(base)])
                with patch.object(sys, "argv", argv):
                    fastwam.main()
                report = fastwam.read(root / "result.json")
                self.assertEqual(report["steps"], 4 if mode == "quick" else 16)
                self.assertEqual(report["accuracy"], "self_test_pass")
                self.assertEqual("performance" in report, mode in ("baseline", "full"))
            self.assertEqual(report["speedup"], 1.)
            self.assertAlmostEqual(report["performance"]["samples_per_s"], 50 / 51)
            plan = yaml.safe_load((base / "plan.yaml").read_text())
            with self.assertRaisesRegex(ValueError, "assets"):
                fastwam.timing(base, plan, {"weights": {}})
            (base / "performance/torch/0/metrics.jsonl").write_text("")
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                fastwam.timing(base, plan, {"weights": dict(size=3, mtime_ns=1)})
