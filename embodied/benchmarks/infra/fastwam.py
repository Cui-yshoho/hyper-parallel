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

"""Public Fast-WAM trial runner. Timing compares two WorldTrainer runs, not upstream throughput."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import yaml

from ..training import runner, suite
from ..training.fastwam_gate import LIMITS
from ..training.metrics import validate_plan, validate_spatial_schedule
from ..training.report import validate_execution, verified_summary

CONFIG = suite.CONFIGS / "native/fastwam.yaml"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def timing(root, plan, inventory):
    """Recompute rates from raw evidence, including a saved baseline, never from result.json."""
    folder = root / "performance/torch"
    raw = read(folder / "archive/records.json")
    if (raw["plan"] != plan or raw["implementation"] != "torch" or not inventory
            or raw["inventory"] != inventory):
        raise ValueError("Timing plan or assets differ")
    validate_execution(plan, "torch", raw)
    summary = verified_summary(plan, raw["repeats"])
    evidence = []
    count = plan["measurement"]["warmup"] + plan["measurement"]["updates"]
    for i, (record,) in enumerate(raw["repeats"]):
        directory = folder / str(i)
        data = (directory / "schedule.json").read_bytes()
        if hashlib.sha256(data).hexdigest() != raw["effective_config"]["spatial_schedule_sha256"]:
            raise ValueError("Timing schedule digest mismatch")
        schedule = json.loads(data)
        validate_spatial_schedule(schedule, count)
        lines = (directory / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if len(lines) != count:
            raise ValueError("Incomplete timing updates")
        for step, line in enumerate(lines, 1):
            row = json.loads(line)
            if row["step"] != step or row["source_windows"] != [schedule["windows"][step - 1]]:
                raise ValueError(f"Incorrect timing window at step {step}")
            for key in ("loss", "loss_video", "loss_action", "grad_norm"):
                if type(row[key]) not in (float, int) or not math.isfinite(row[key]) or row[key] < 0:
                    raise ValueError(f"Invalid timed {key} at step {step}")
        evidence.append((schedule, record["work"]))
    if any(item != evidence[0] for item in evidence):
        raise ValueError("Timing repeats used different windows or supervision")
    stats = summary["statistics"]
    return (dict(samples_per_s=stats["samples_per_s"]["median"],
                 peak_gib=stats["peak_allocated_bytes"]["maximum"] / 2**30,
                 rounds=[r["samples_per_s"] for r in summary["runs"]]),
            (raw["environment"], raw["effective_config"]["optimizer_groups"], evidence[0]))


def run(args, report):
    root = args.output.resolve()
    plan = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    plan["hardware"]["device"] = "npu"
    baseline_plan = plan.copy()
    if args.loader is not None:
        plan["loader"] = args.loader
    if args.resident_encoders:
        plan["resident_encoders"] = args.resident_encoders
    validate_plan(plan)
    runner.support(plan, "torch")
    source = yaml.safe_dump(plan)
    path = root / "plan.yaml"
    path.write_text(source, encoding="utf-8")
    steps = 4 if args.mode == "quick" else 16
    report["steps"] = steps
    check = suite._run("accuracy", path, root / "accuracy",
                       ["--trajectory", "--fastwam-self-test", "--steps", str(steps),
                        "--reference-python", args.reference_python], "accuracy.json")
    report["accuracy"] = check["status"]
    if check["status"] != "self_test_pass":
        raise ValueError(check.get("reason") or "See accuracy.log and accuracy/accuracy.json")
    rows = check["observations"]
    if [r["step"] for r in rows] != list(range(1, steps + 1)):
        raise ValueError("Incomplete accuracy observations")
    report["max_relative_error"] = {
        k: max(row["checks"][k]["relative_error"] or 0 for row in rows) for k in LIMITS}
    if args.mode in ("quick", "check"):
        return
    prior = None
    if args.mode == "full":
        receipt = read(args.baseline / "result.json")
        if (receipt.get("mode"), receipt.get("status"), receipt.get("accuracy")) != (
                "baseline", "passed", "self_test_pass"):
            raise ValueError("Expected a successful baseline run before optimization")
        prior = timing(args.baseline, baseline_plan, check["inventory"])
    folder = root / "performance"
    folder.mkdir()
    (folder / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    runner._run(plan, source, "torch", folder, sys.executable, 3600, spatial=True)
    result, evidence = timing(root, plan, check["inventory"])
    schedule = evidence[2][0]
    if schedule["windows"][:steps] != [row["sources"][0] for row in rows]:
        raise ValueError("Accuracy and timing windows differ")
    report["performance"] = result
    if prior:
        if prior[1] != evidence:
            raise ValueError("Baseline environment, optimizer, windows or supervision differ")
        report["baseline_samples_per_s"] = prior[0]["samples_per_s"]
        report["speedup"] = result["samples_per_s"] / report["baseline_samples_per_s"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=("quick", "check", "baseline", "full"), default="quick")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--reference-python", default=os.environ.get("REFERENCE_PYTHON") or sys.executable)
    parser.add_argument("--loader", type=yaml.safe_load)
    parser.add_argument("--resident-encoders", nargs="+", choices=("text_encoder",))
    args = parser.parse_args()
    if (args.mode == "full") != (args.baseline is not None):
        parser.error("Only full requires --baseline PATH")
    if args.mode == "baseline" and (args.loader is not None or args.resident_encoders):
        parser.error("Measure baseline before edits using the default recipe")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(mode=args.mode, status="failed", quality_verified=False)
    try:
        run(args, report)
        report["status"] = "passed"
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        report["reason"] = str(exc)
    data = json.dumps(report, indent=2, allow_nan=False)
    (args.output / "result.json").write_text(data + "\n", encoding="utf-8")
    print(data)
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
