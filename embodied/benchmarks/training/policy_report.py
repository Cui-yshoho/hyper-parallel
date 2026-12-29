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

"""Recompute complete Spatial learning curves and paired closed-loop outcomes from raw records."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
from statistics import NormalDist

from .curves import trend

HORIZONS = {"pi05": 10, "fastwam": 10, "openwam_alpha": 32, "cosmos3_edge": 32,
            "cosmos3_nano": 16, "groot_n17": 16}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit_curve(root, *, nano_stage=False):
    """Verify the complete training history and the composition of every held-out panel."""
    spec = _read(root / "spec.json")
    model = spec.get("model") or spec["config"]["model"]
    steps = spec.get("steps") or spec["config"]["training"]["steps"]
    if nano_stage and (model != "cosmos3_nano" or type(steps) is not int or steps < 2):
        raise ValueError("Expected a completed Nano stage")
    if spec["global_batch"] != 4 or (not nano_stage and steps != 1000) or spec.get("draws", 1) != 1:
        raise ValueError("Expected 1,000 updates, global batch four and one draw per validation window")
    panel = {(row["index"], row["episode"], row["task"]) for row in spec["held_out"]}
    excluded = {episode for _, episode, _ in panel}
    tasks = {task for _, _, task in panel}
    if len(spec["held_out"]) != 40 or len({p[0] for p in panel}) != 40 or len(excluded) != 10 or len(tasks) != 10 or any(
            len({episode for _, episode, name in panel if name == task}) != 1 or
            sum(name == task for _, _, name in panel) != 4 for task in tasks):
        raise ValueError("Expected four windows from a different held-out demonstration for each task")
    training = [json.loads(line) for line in (root / "training.jsonl").read_text().splitlines()]
    if [row["step"] for row in training] != list(range(1, steps + 1)):
        raise ValueError("Missing or out-of-order training updates")
    seen = set()
    for row in training:
        windows = row["source_windows"]
        positions = {(w["episode"], w["frame"]) for w in windows}
        if (len(windows) != 4 or len(positions) != 4 or seen.intersection(positions)
                or any(w["episode"] in excluded for w in windows)):
            raise ValueError(f"Invalid training windows at step {row['step']}")
        seen.update(positions)
        if not math.isfinite(row["grad_norm"]):
            raise ValueError("Non-finite gradient norm")
    checks = _read(root / "validation.json")
    expected_checks = set(range(0, steps + 1, 100)) | {steps}
    boundaries = spec.get("resume_steps", [])
    if boundaries:
        if (not spec.get("resumed_from") or any(type(n) is not int or not 0 < n < steps for n in boundaries)
                or boundaries != sorted(set(boundaries))):
            raise ValueError("Invalid resume boundary")
        expected_checks.update(boundaries)
    if nano_stage:
        expected_checks.update(spec.get("export_steps", []))
    if [row["step"] for row in checks] != sorted(expected_checks):
        raise ValueError("Incomplete validation curve")
    reference = None
    keys = ["loss"] if model == "pi05" else ["loss", "loss_action", "loss_video"]
    for row in checks:
        points = row["observations"]
        identity = sorted((p["index"], p["episode"], p["task"], p["count"], p["seed"]) for p in points)
        if len(points) != len(panel) or {p[:3] for p in identity} != panel or any(
                count <= 0 or seed != 100000 + index for index, _, _, count, seed in identity):
            raise ValueError("Validation sample or seed mismatch")
        if reference and identity != reference:
            raise ValueError("Validation supervision changed")
        reference = identity
        for key in keys:
            value = sum(p["values"][key] * p["count"] for p in points) / sum(p["count"] for p in points)
            if not math.isfinite(value) or not math.isclose(row[key], value, rel_tol=1e-10):
                raise ValueError(f"Invalid weighted {key} at step {row['step']}")
    result = _read(root / "result.json")
    curves = [{k: v for k, v in row.items() if k != "observations"} for row in checks]
    summaries = {key: trend([row[key] for row in training]) for key in keys}
    if result["steps"] != steps or result["training"] != summaries["loss"] or result["validation"] != curves:
        raise ValueError("Training summary contradicts the raw history")
    return dict(model=model, global_batch=4, steps=steps, training=summaries, validation=curves)


def episodes(root, model, *, horizon=None):
    """Require exactly ten distinct trials per Spatial task, using the project's seed schedule."""
    spec = None
    records = []
    for task in range(10):
        data = _read(root / f"task-{task}.json")
        if spec is None:
            spec = data["spec"]
        if spec != data["spec"] or spec["model"] != model or spec["suite"] != "libero_spatial" or (
                spec["episodes"], spec["seed"], spec["settle_steps"], spec["max_steps"]) != (10, 42, 10, 280):
            raise ValueError("Inconsistent rollout configuration")
        if spec["horizon"] != (HORIZONS[model] if horizon is None else horizon):
            raise ValueError("Unexpected replanning horizon")
        if model == "pi05" and spec.get("gripper") != "binary_open_to_libero":
            raise ValueError("Unverified pi05 gripper conversion")
        if len(data["records"]) != 10:
            raise ValueError(f"Incomplete task {task}")
        for i, row in enumerate(data["records"]):
            if (row["task"], row["episode"], row["seed"]) != (task, i, i + 42):
                raise ValueError("Invalid episode identity")
            if (type(row["success"]) is not bool or not 1 <= row["steps"] <= 280
                    or not re.fullmatch("[0-9a-f]{64}", row["initial"])):
                raise ValueError("Invalid episode outcome")
            records.append(row)
    if len({r["initial"] for r in records}) != 100:
        raise ValueError("Repeated initial state")
    return spec, records


def success(rows):
    """Report counts and the Wilson interval, treating trials as independent."""
    n = len(rows)
    successes = sum(r["success"] for r in rows)
    p, z = successes / n, NormalDist().inv_cdf(0.975)
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    per_task = Counter(r["task"] for r in rows if r["success"])
    return dict(successes=successes, episodes=n, ci95=[max(0, center - radius), min(1, center + radius)],
                per_task=[per_task[i] for i in range(10)])


def report(root, final, initial=None):
    """Keep the comparison with the starting policy separate from inter-framework parity."""
    data = audit_curve(root)
    spec, rows = episodes(final, data["model"])
    expected = root / f"step-{data['steps']}" / "export"
    if Path(spec["export"]).resolve() != expected.resolve():
        raise ValueError("Endpoint policy path does not match training run")
    if data["model"] == "cosmos3_nano":
        trained = _read(root / "spec.json").get("frequencies")
        manifest = expected / "frequencies.json"
        if trained is not None or manifest.exists():
            if (not isinstance(trained, dict) or set(trained) != {"inv_freq", "_timestep_frequencies"}
                    or not manifest.is_file() or trained != _read(manifest) or trained != spec.get("frequencies")):
                raise ValueError("Nano training, export and rollout frequency records must agree")
            data["frequencies"] = trained
    data.update(horizon=spec["horizon"], final=success(rows))
    if initial is not None:
        other, before = episodes(initial, data["model"])
        if Path(other["export"]).resolve() == expected.resolve() or dict(other, export=spec["export"]) != spec:
            raise ValueError("Initial and final policy protocols differ")
        if any(a["initial"] != b["initial"] for a, b in zip(before, rows)):
            raise ValueError("Unpaired simulator initial states")
        data.update(initial=success(before), gained=sum(not a["success"] and b["success"] for a, b in zip(before, rows)),
                    lost=sum(a["success"] and not b["success"] for a, b in zip(before, rows)))
    return data


def add_to_panel(path, data):
    """Insert one verified result while retaining the other policies and performance tables."""
    source = path.read_text(encoding="utf-8")
    match = re.search(r"^const policies = (.*?);$", source, re.MULTILINE | re.DOTALL)
    if not match:
        raise ValueError("--panel requires a legacy policy table. Use --output alone for current reports.")
    results = json.loads(match.group(1))
    results[data["model"]] = data
    payload = json.dumps(results, indent=2, sort_keys=True, allow_nan=False).replace("<", r"\u003c")
    path.write_text(source[:match.start(1)] + payload + source[match.end(1):], encoding="utf-8")


def main():
    """Recompute one policy result and optionally update a standalone panel."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--final", type=Path, required=True)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--panel", type=Path, help="Update a legacy template containing a policy table")
    args = parser.parse_args()
    data = report(args.root, args.final, args.initial)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, allow_nan=False, indent=2)
    if args.panel:
        add_to_panel(args.panel, data)


if __name__ == "__main__":
    main()
