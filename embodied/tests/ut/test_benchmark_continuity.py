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

"""Exercise the actual checkpoint path and reject corrupted benchmark evidence."""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from benchmarks.training.continuity import configure
from benchmarks.training.curves import _validate_work, compare_curve, evaluate
from benchmarks.training.gradient import check_gradients, reference_shard
from benchmarks.training.suite import main


class TestContinuity(unittest.TestCase):
    """Check reduction, replay and curve gates independently."""

    def test_reject_invalid_specs(self) -> None:
        """Do not silently skip a restart, accumulation or a nonfinite threshold."""
        source = Path(__file__).resolve().parents[2] / "benchmarks/training/configs/smoke_fsdp.yaml"
        plan = yaml.safe_load(source.read_text())
        defaults = dict(steps=8, split=4, accumulation=2, atol=0, rtol=0, grad_atol=0, grad_rtol=0)
        for override in (dict(split=0), dict(split=8), dict(accumulation=1), dict(grad_atol=-1),
                         dict(target=float("nan")), dict(rtol=float("inf"))):
            with self.subTest(override=override), self.assertRaises(ValueError):
                configure(plan, **dict(defaults, **override))

    def test_gradient_scale_and_tail(self) -> None:
        """Catch an extra replica factor even on uneven or empty gradient shards."""
        grad = torch.arange(15.0).reshape(5, 3)
        pieces = [reference_shard(grad, i, 4) for i in range(4)]
        self.assertEqual([len(v) for v in pieces], [2, 2, 1, 0])
        self.assertTrue(torch.equal(torch.cat(pieces), grad))
        expected = {"weight": pieces[0]}
        result = check_gradients(expected, {"weight": pieces[0] * 2}, 0, 0)
        self.assertEqual(result["mismatches"], 5)
        self.assertEqual(result["first"]["index"], 1)
        for invalid in (grad, pieces[0].half(), pieces[0] * float("nan")):
            with self.assertRaises(ValueError):
                check_gradients(expected, {"weight": invalid}, 0, 0)

    def test_weighted_work(self) -> None:
        """Use the total valid count across all ranks and all microbatches."""
        plan = dict(model="smoke", batch=dict(micro=1, accumulation=2))
        metrics = dict(step=1, loss=0.1, grad_norm=0.2, window_ids=[0, 2, 1, 3], valid=10)
        ranks = [[dict(metrics=metrics, batches=[dict(inputs="a", rng="b", count=k) for k in counts])]
                 for counts in ((1, 3), (2, 4))]
        _validate_work(ranks, plan, 64, "valid")
        for wrong in (dict(valid=4), dict(window_ids=[0, 1, 2, 3])):
            with patch.dict(metrics, wrong), self.assertRaises(ValueError):
                _validate_work(ranks, plan, 64, "valid")
        ranks[0][0]["batches"].pop()
        with self.assertRaises(ValueError):
            _validate_work(ranks, plan, 64, "valid")

    def test_curve_tolerance_excludes_rng(self) -> None:
        """Allow an explicit scalar tolerance while keeping random state exact."""
        row = dict(metrics=dict(step=1, loss=0.1, loss_action=0.05), batches=[dict(rng="seed")])
        shifted = dict(row, metrics=dict(row["metrics"], loss_action=0.051))
        with self.assertRaises(ValueError):
            compare_curve([row], [shifted], 0, 0)
        compare_curve([row], [shifted], 0.002, 0)
        with self.assertRaises(ValueError):
            compare_curve([row], [dict(shifted, batches=[dict(rng="other")])], 1, 1)

    def test_curve_preserves_rank_work(self) -> None:
        """Host timings may change across a restart, rank identity and batch size may not."""
        details = dict(rank=0, batch_bytes=128, dataset_read_host_ms=4, batch_prepare_host_ms=1)
        row = dict(metrics=dict(step=1, loss=0.1, data_by_rank=[details]), batches=[])
        other = dict(details, dataset_read_host_ms=2, batch_prepare_host_ms=3)
        resumed = dict(row, metrics=dict(row["metrics"], data_by_rank=[other]))
        compare_curve([row], [resumed], 0, 0)
        for field in ("rank", "batch_bytes"):
            other[field] += 1
            with self.assertRaisesRegex(ValueError, field):
                compare_curve([row], [resumed], 1, 1)
            other[field] -= 1

    def test_real_cpu_restart(self) -> None:
        """Launch a fresh process, replay and check that corrupt evidence fails."""
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "suite"
            args = ["suite", "--track", "backends", "--phase", "continuity", "--models", "smoke",
                    "--steps", "6", "--split", "3", "--accumulation", "3", "--deterministic",
                    "--output", str(output)]
            with patch.object(sys, "argv", args):
                main()
            with (output / "results.csv").open(encoding="utf-8-sig") as stream:
                result = next(csv.DictReader(stream))
            self.assertEqual(result["accuracy"], "matched")
            self.assertEqual(result["global_batch"], "3")
            root = output / "smoke/continuity"
            spec = json.loads((root / "spec.json").read_text())
            self.assertTrue(spec["deterministic"])
            self.assertFalse(evaluate(root, spec)["reduction_verified"])
            self.assertEqual(evaluate(root, dict(spec, target=0.0))["status"], "mismatch")
            original = root / "torch/rank-0.json"
            clean = original.read_text()
            record = json.loads(clean)
            record["checks"][1].update(mismatches=1, first=dict(parameter="bias", index=0))
            original.write_text(json.dumps(record))
            result = evaluate(root, spec)
            self.assertEqual(result["status"], "mismatch")
            self.assertIn("microbatch 2", result["differences"][0])
            original.write_text(clean)
            file = root / "torch-resume/rank-0.json"
            saved = file.read_text()
            for field in ("moments", "rng", "model"):
                state = json.loads(saved)
                state["boundary"][field] = {}
                file.write_text(json.dumps(state))
                with self.assertRaisesRegex(ValueError, "restored state"):
                    evaluate(root, spec)
            state = json.loads(saved)
            state["final"]["moments"]["bias"][0] = "changed"
            file.write_text(json.dumps(state))
            result = evaluate(root, spec)
            self.assertEqual(result["status"], "mismatch")
            self.assertEqual(result["backends"]["torch"]["replay"], dict(restore=True, curve=True, final=False))
            file.write_text(saved)
            trace = root / "torch-resume/curve-0.jsonl"
            trace.write_text(trace.read_text().splitlines()[0])
            with self.assertRaisesRegex(ValueError, "steps"):
                evaluate(root, spec)
            file.unlink()
            with self.assertRaises(FileNotFoundError):
                evaluate(root, spec)
