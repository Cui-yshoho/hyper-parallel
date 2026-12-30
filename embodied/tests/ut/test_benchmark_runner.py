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

"""Integration checks with a real CPU trainer and a stand-in for the LeRobot runtime."""

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import yaml

from benchmarks.training.adapters.lerobot import arguments, observe
from benchmarks.training.runner import _check_work, main, support
from embodied.config import load_config
from embodied.train import run

CONFIGS = Path(__file__).resolve().parents[2] / "benchmarks/training/configs"


class TestRunner(unittest.TestCase):
    """Check process boundaries and evidence against fixed plans."""

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_native_work_must_match_each_step(self):
        names = ["openwam", "torch"]
        plan = {"model": "cosmos3_edge", "implementations": names, "hardware": {"device": "npu"}}
        results = {name: {"status": "measured"} for name in names}
        plan["measurement"] = dict(warmup=0, updates=2, repeats=3)
        counts = [{"valid_frames": 9, "valid_action_elements": n} for n in (310, 320)]
        repeats = [[{"work": counts}] for _ in range(3)]
        for name in names:
            path = self.root / name / "archive/records.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({"repeats": repeats}))
        _check_work(plan, self.root, results, spatial=False)
        self.assertEqual(results["torch"]["status"], "measured")
        missing = {name: dict(status="measured") for name in names}
        _check_work(plan, self.root, missing, spatial=True)
        self.assertEqual([missing[k]["status"] for k in names], ["inconclusive"] * 2)
        repeats[2][0]["work"] = counts[::-1]
        path.write_text(json.dumps({"repeats": repeats}))
        _check_work(plan, self.root, results, spatial=False)
        self.assertEqual([results[k]["status"] for k in names], ["inconclusive"] * 2)

    def test_groot_spatial_requires_timing_evidence(self):
        """The legacy GR00T single-card path cannot stand in for a Spatial timing run."""
        names = ["lerobot", "torch"]
        plan = dict(model="groot_n17", implementations=names, hardware=dict(device="npu"),
                    measurement=dict(warmup=1, updates=1, repeats=3))
        results = {name: dict(status="measured") for name in names}
        _check_work(plan, self.root, results, spatial=True)
        self.assertEqual([results[k]["status"] for k in names], ["inconclusive"] * 2)

    def test_spatial_schedule_must_match_archive_and_both_sides(self) -> None:
        """Equal supervision counts alone cannot prove equal windows."""
        names = ["openwam", "torch"]
        plan = dict(model="cosmos3_edge", implementations=names, hardware=dict(device="npu"))
        plan["measurement"] = dict(warmup=1, updates=1, repeats=1)
        schedule = json.dumps(dict(indices=[1, 2], windows=[dict(episode=11, frame=i) for i in (0, 1)],
                                   held=[dict(episode=i // 4, task=str(i // 4), index=100 + i)
                                         for i in range(40)])).encode()
        config = dict(spatial_schedule_sha256=hashlib.sha256(schedule).hexdigest())
        results = {name: dict(status="measured", effective_config=config) for name in names}
        for name in names:
            root = self.root / name
            (root / "archive").mkdir(parents=True)
            (root / "0").mkdir()
            (root / "0/schedule.json").write_bytes(schedule)
            metrics = root / "0/metrics.jsonl"
            metrics.write_text('{"step":1,"loss":1}\n{"step":2,"loss":2}\n')
            records = dict(effective_config=config, repeats=[[dict(work=[dict(frames=9)])]])
            (root / "archive/records.json").write_text(json.dumps(records))
        _check_work(plan, self.root, results)
        self.assertEqual(results["torch"]["status"], "measured")
        metrics.unlink()
        missing = {name: dict(status="measured", effective_config=config) for name in names}
        _check_work(plan, self.root, missing)
        self.assertEqual(missing["torch"]["status"], "inconclusive")
        metrics.write_text('{"step":1,"loss":1}\n{"step":2,"loss":3}\n')
        _check_work(plan, self.root, results)
        self.assertIn("step 2", results["torch"]["reason"])
        results = {name: dict(status="measured", effective_config=config) for name in names}
        (self.root / "torch/0/schedule.json").write_bytes(b"[1]")
        _check_work(plan, self.root, results)
        self.assertEqual([results[name]["status"] for name in names], ["inconclusive"] * 2)

    def test_real_world_trainer(self) -> None:
        """Restart from the same seed and exclude warmup from throughput."""
        out = self.root / "results"
        plan = yaml.safe_load((CONFIGS / "smoke.yaml").read_text())
        plan["loader"] = dict(num_workers=1, timeout=90)
        path = self.root / "smoke.yaml"
        path.write_text(yaml.safe_dump(plan))
        argv = ["runner", str(path), "--output", str(out)]
        with patch.object(sys, "argv", argv):
            main()
            with self.assertRaises(FileExistsError):
                main()
        rows = []
        for index in range(2):
            path = out / "torch" / str(index) / "metrics.jsonl"
            rows.append([json.loads(line) for line in path.read_text().splitlines()])
        self.assertEqual(len(rows[0]), 4)
        self.assertEqual([r["loss"] for r in rows[0]], [r["loss"] for r in rows[1]])
        self.assertIn("batch_prepare_host_ms", rows[0][0])
        self.assertIn("dataset_read_host_ms", rows[0][0])
        result = json.loads((out / "comparison.json").read_text())["torch"]
        self.assertEqual(result["statistics"]["samples"]["median"], 6)
        self.assertFalse(result["quality_verified"])
        self.assertEqual(result["effective_config"]["loader"],
                         dict(num_workers=1, timeout=90, prefetch_factor=1, async_h2d=False))

    def test_unsupported_layout(self) -> None:
        """Prevent silent downgrade and single-rank Hyper attribution."""
        plan = yaml.safe_load((CONFIGS / "groot.yaml").read_text())
        support(plan, "hyper")
        for loader in ({"num_workers": True}, {"foo": 3}, {"prefetch_factor": 0}, "invalid"):
            with self.assertRaises(ValueError):
                support(dict(plan, loader=loader), "torch")
        with self.assertRaises(ValueError):
            support(plan, "lerobot")
        plan["parallel"]["strategy"] = "ddp"
        with self.assertRaises(ValueError):
            support(plan, "torch")
        with self.assertRaises(ValueError):
            support(yaml.safe_load((CONFIGS / "smoke.yaml").read_text()), "hyper")

    def test_worker_failure(self) -> None:
        """A worker exit cannot produce a successful archive."""
        plan = yaml.safe_load((CONFIGS / "groot_single.yaml").read_text())
        plan["implementations"] = ["lerobot"]
        path = self.root / "plan.yaml"
        path.write_text(yaml.safe_dump(plan))
        output = self.root / "failed"
        argv = ["runner", str(path), "--output", str(output), "--lerobot-python", "/bin/false"]
        with patch.object(sys, "argv", argv), self.assertRaises(SystemExit):
            main()
        self.assertEqual(json.loads((output / "comparison.json").read_text())["lerobot"]["status"], "failed")
        self.assertFalse((output / "lerobot/archive").exists())

    def test_external(self) -> None:
        """Verify native hooks include data loading, count real indices and restore the module."""
        plan = yaml.safe_load((CONFIGS / "groot_single.yaml").read_text())
        plan["hardware"]["device"] = "cpu"
        plan["measurement"].update(warmup=1, updates=2)
        support(plan, "lerobot")
        weights = self.root / "hf_weights/GR00T-N1.7-3B"
        dataset = self.root / "data/LIBERO_LeRobot_v3/libero_spatial"
        for path in (weights / "config.json", dataset / "meta/info.json"):
            path.parent.mkdir(parents=True)
            path.write_text("{}")
        with patch.dict(os.environ, ASSET_ROOT=str(self.root)):
            argv = arguments(plan, self.root)
        self.assertIn("--steps=3", argv)
        self.assertIn("--policy.push_to_hub=false", argv)
        accelerator = SimpleNamespace(device=SimpleNamespace(type="cpu"), num_processes=1,
                                      gradient_accumulation_steps=1, sync_gradients=True,
                                      optimizer_step_was_skipped=False)
        cfg = SimpleNamespace(policy=SimpleNamespace(type="groot", base_model_path=weights),
                              dataset=SimpleNamespace(root=dataset), seed=42, steps=3, batch_size=1,
                              to_dict=lambda: {})
        parameter = torch.nn.Parameter(torch.ones(1))
        optimizer = torch.optim.AdamW([parameter])

        def update(**kw):
            parameter.grad = torch.ones_like(parameter)
            optimizer.step()
            return SimpleNamespace(loss=SimpleNamespace(val=0.1)), {}

        native = SimpleNamespace(make_accelerator=lambda _: accelerator, cycle=iter, update_policy=update)

        def train():
            acc = native.make_accelerator(cfg)
            batches = native.cycle([{"index": [i], "action_mask": torch.ones(1)} for i in range(3)])
            for _ in range(3):
                native.update_policy(batch=next(batches), accelerator=acc, optimizer=optimizer)

        native.main = train
        with patch.dict(os.environ, ASSET_ROOT=str(self.root)):
            result = observe(native, argv, plan, self.root)
        self.assertIs(native.cycle, iter)
        self.assertEqual(result["record"]["global_samples"], [1, 1])
        accelerator.optimizer_step_was_skipped = True
        with patch.dict(os.environ, ASSET_ROOT=str(self.root)), self.assertRaisesRegex(ValueError, "Incomplete"):
            observe(native, argv, plan, self.root)

    def test_resume_rejects_changed_metadata(self) -> None:
        """A path can remain constant while its statistics change."""
        cfg = load_config("smoke", ["training.steps=2"])
        cfg["data"]["path"] = str(self.root)
        stats = self.root / "meta/stats.json"
        stats.parent.mkdir()
        stats.write_text("{}")
        cfg["output_dir"] = str(self.root / "first")
        run(cfg)
        stats.write_text('{"mean": 1}')
        cfg["training"]["steps"] = 3
        cfg["output_dir"] = str(self.root / "second")
        with self.assertRaisesRegex(ValueError, "Resume requires"):
            run(cfg, self.root / "first/step-2")
