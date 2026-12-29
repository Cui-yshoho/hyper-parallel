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

"""Compare three DrivingSDK repeats with a separately verified EmbodiedBench baseline."""

import argparse
import json
import math
import statistics
from pathlib import Path

from benchmarks.training.drivingsdk import COMMITS
from benchmarks.training.metrics import summarize_repeats
from benchmarks.training.panel import measure


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _losses(directory):
    lines = (directory / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    if [row["step"] for row in rows] != list(range(1, 61)):
        raise ValueError("Expected 60 consecutive WAM updates")
    return [row["loss"] for row in rows]


def _replay(base, path, index):
    original = base / "reference" / str(index)
    a, b = (_read(p / "result.json") for p in (original, path))
    backend = a["gate"]["upstream"]
    if (
        a["plan"] != b["plan"]
        or b["commit"] != COMMITS[backend]
        or a["inputs"] != b["inputs"]
        or _read(original / "initial.json") != _read(path / "initial.json")
    ):
        raise ValueError("Replay revision, weights, plan or input batches differ")
    return backend, a["plan"], [b["record"]], a["losses"], b["losses"], a["probes"] == b["probes"]


def _check_window(a, b):
    if (
        a["work"] != b["work"]
        or len(b["work"]) != 50
        or b["optimizer"]["start"] != 10
        or b["optimizer"]["end"] != 60
        or b["optimizer"]["changed"] <= 0
        or any(a["optimizer"][k] != b["optimizer"][k] for k in ("active", "groups"))
    ):
        raise ValueError("Effective supervision or optimizer window differs")


def _wam(base, path, index):
    plan = _read(base / "performance/plan.json")
    backend = plan["implementations"][0]
    original = base / "performance" / backend / str(index)
    a, b = (_read(p / "rank-0.json") for p in (original, path))
    if (
        b["assets"]["commit"] != COMMITS[backend]
        or _read(path / "plan.json") != plan
        or any(a[k] != b[k] for k in ("inventory", "effective_config", "environment"))
        or _read(original / "schedule.json") != _read(path / "schedule.json")
    ):
        raise ValueError("WAM revision, config, assets or training windows differ")
    _check_window(a["record"], b["record"])
    return backend, plan, [b["record"]], _losses(original), _losses(path), None


def _nano(base, path, index):
    original = base / "performance" / str(index) / "cosmos_step"
    records = []
    for rank in range(8):
        name = f"rank-{rank}.json"
        a, b = (_read(p / name) for p in (original, path))
        if b["rank"] != rank or a["environment"] != b["environment"]:
            raise ValueError("Nano rank, environment, DCP metadata or initialization differs")
        _check_window(a, b)
        records.append(b)
        if index == 0:
            for step in (1, 2):
                file = f"rank-{rank}-step-{step}.json"
                ref = _read(base / "accuracy/cosmos_step" / file)
                sdk = _read(path.parent / "check" / file)
                if any(ref[k] != sdk[k] for k in ("inputs", "frequencies")):
                    raise ValueError("Nano input or frequency hash mismatch")
    losses = [row["loss"] for row in _read(path / "losses.json")]
    refs = [_read(base / f"accuracy/cosmos_step/rank-0-step-{i}.json")["metrics"]["loss"] for i in range(1, 61)]
    return "cosmos", _read(base / "plan.json"), records, refs, losses, None


def compare(base: Path, sdk: Path) -> dict:
    """Compare an independent set of patched runs with the verified pair.

    Args:
        base: Directory with the original accuracy evidence and timed pair.
        sdk: Directory with three patched runs and, for Nano, two diagnostic steps.

    Returns:
        Timing windows and loss differences without assigning an accuracy verdict.
    """
    model, track, original = measure(base)
    worker = {"official": _replay, "native": _wam, "reference": _nano}[track]
    if model == "pi05" and track != "official":
        raise ValueError("The DrivingSDK replay uses the 32-dimensional OpenPI objective")
    repeats, traces, probes = [], [], []
    for index in range(3):
        backend, plan, records, reference, losses, probe_match = worker(base, sdk / str(index), index)
        if len(losses) != 60 or len(reference) != 60 or not all(map(math.isfinite, reference + losses)):
            raise ValueError("Expected finite loss for each warmup and measured step")
        repeats.append(records)
        traces.append(losses)
        probes.append(probe_match)
    if traces[0] != traces[1] or traces[0] != traces[2]:
        raise ValueError("DrivingSDK loss traces differ across repeats")
    summary = summarize_repeats(plan, repeats)
    runs = [[r["elapsed_s"], r["peak_allocated_bytes"]] for r in summary["runs"]]
    diff = [x - y for x, y in zip(traces[0], reference, strict=True)]
    return {
        "model": model,
        "track": track,
        "commit": COMMITS[backend],
        "baseline": original["runs"],
        "runs": runs,
        "max_abs": max(map(abs, diff)),
        "mean_signed": statistics.mean(diff),
        "first_diff": next((i for i, value in enumerate(diff, 1) if value), None),
        "probe_match": None if probes[0] is None else all(probes),
    }


def main() -> None:
    """Read one model at a time so different local directory layouts are supported."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("sdk", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.baseline, args.sdk), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
