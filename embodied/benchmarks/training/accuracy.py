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

"""Compare untimed WorldTrainer updates on identical rank layouts. Run outside torchrun."""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import yaml

from .metrics import validate_plan
from .report import validate_execution
from .runner import REFERENCES, launch_worker, support


def _diff(left, right, path, stats, atol=0.0, rtol=0.0):
    if type(left) is not type(right):
        raise ValueError(f"{path}: different types")
    if isinstance(left, dict):
        if left.keys() != right.keys():
            raise ValueError(f"{path}: different fields {sorted(left.keys() ^ right.keys())[:3]}")
        for key in left:
            _diff(left[key], right[key], f"{path}.{key}", stats, atol, rtol)
    elif isinstance(left, list):
        if len(left) != len(right):
            raise ValueError(f"{path}: different lengths")
        for index, (ref, candidate) in enumerate(zip(left, right)):
            _diff(ref, candidate, f"{path}[{index}]", stats, atol, rtol)
    elif isinstance(left, float):
        if not math.isfinite(left) or not math.isfinite(right):
            raise ValueError(f"{path}: nonfinite value")
        error = abs(left - right)
        stats["max_abs"] = max(stats["max_abs"], error)
        if error > atol + rtol * abs(left):
            raise ValueError(f"{path}: reference={left}, candidate={right}, abs={error}")
    elif left != right:
        raise ValueError(f"{path}: {str(left)[:80]} != {str(right)[:80]}")


def compare_step(ref: dict, other: dict, atol: float, rtol: float) -> dict:
    """Keep identifiers, masks, counts, frozen values and starting weights exact."""
    stats = {key: {"max_abs": 0.0} for key in ("metrics", "grad", "delta", "moments")}
    exact = {"max_abs": 0.0}
    _diff(ref["batches"], other["batches"], "batches", exact)
    _diff(ref["rng"], other["rng"], "forward_rng", exact)
    _diff(ref["frozen"], other["frozen"], "frozen", exact)
    _diff(ref["metrics"], other["metrics"], "metrics", stats["metrics"], atol, rtol)
    if not ref["probes"] or ref["probes"].keys() != other["probes"].keys():
        raise ValueError("Missing or different trainable parameter names")
    for name, values in ref["probes"].items():
        candidate = other["probes"][name]
        for key in ("dtype", "shape", "initial", "grad", "delta", "moments"):
            # On later steps, starting weights already include the preceding numerical differences.
            if key in stats:
                _diff(values[key], candidate[key], f"{name}.{key}", stats[key], atol, rtol)
            elif key == "initial" and ref["metrics"]["step"] > 1:
                _diff(values[key], candidate[key], f"{name}.{key}", exact, atol, rtol)
            else:
                _diff(values[key], candidate[key], f"{name}.{key}", exact)
    return stats


def compare(plan: dict, root: Path, names: list[str], atol: float, rtol: float) -> list:
    """Read one rank and one step at a time, and stop at the first invalid observation."""
    results = []
    steps = plan["measurement"]["updates"]
    for rank in range(plan["hardware"]["devices"]):
        metadata = []
        for directory, name in zip(("reference", "candidate"), names):
            data = json.loads((root / directory / f"rank-{rank}.json").read_text(encoding="utf-8"))
            validate_execution(plan, name, data)
            if data["record"]["rank"] != rank:
                raise ValueError("Unexpected rank")
            recipe = data["assets"]["recipe"]
            if recipe["distributed"].pop("backend") != ("torch" if name.endswith("_step") else name):
                raise ValueError("Wrong recipe backend")
            metadata.append([data["record"], recipe, data["assets"]["provenance"]["descriptor_sha256"],
                             data["environment"]])
        _diff(*metadata, f"rank {rank} training configuration", {"max_abs": 0.0})
        filename = f"trace-{rank}.jsonl"
        with (root / "reference" / filename).open() as first, (root / "candidate" / filename).open() as second:
            for step in range(1, steps + 1):
                try:
                    pair = [json.loads(stream.readline()) for stream in (first, second)]
                    for item in pair:
                        row = item["metrics"]
                        if row["step"] != step or len(row["window_ids"]) != plan["batch"]["global"]:
                            raise ValueError("Incorrect update or global batch")
                        if len(item["rng"]) != len(item["batches"]):
                            raise ValueError("Missing forward RNG state")
                        if len(item["batches"]) != plan["batch"]["accumulation"]:
                            raise ValueError("Incomplete microbatches")
                        if not all(math.isfinite(row[key]) for key in ("loss", "grad_norm")):
                            raise ValueError("Invalid loss or gradient norm")
                    stats = compare_step(*pair, atol, rtol)
                    for key, probe in pair[0]["probes"].items():
                        if probe["grad"] is not None and set(probe["moments"]) != {"exp_avg", "exp_avg_sq"}:
                            raise ValueError(f"Missing Adam moments for {key}")
                except (KeyError, ValueError, TypeError) as exc:
                    raise ValueError(f"rank {rank}, step {step}: {exc}") from exc
                probes = pair[0]["probes"]
                results.append(dict(rank=rank, step=step, loss=pair[0]["metrics"]["loss"],
                                    grad_norm=pair[0]["metrics"]["grad_norm"], errors=stats,
                                    candidate_loss=pair[1]["metrics"]["loss"],
                                    candidate_grad_norm=pair[1]["metrics"]["grad_norm"],
                                    gradient_samples=sum(len(p["grad"] or []) for p in probes.values()),
                                    changed_samples=sum(v != 0 for p in probes.values() for v in p["delta"])))
            if first.read().strip() or second.read().strip():
                raise ValueError("Unexpected extra updates")
    if not any(row["gradient_samples"] and row["changed_samples"] for row in results):
        raise ValueError("No sampled gradient and parameter update observed")
    return results


def compare_native(plan, root, names, report, atol, rtol):
    """Compare independently observed updates, retaining both losses even on an input mismatch."""
    steps = plan["measurement"]["updates"]
    folders = [root / part for part in ("reference", "candidate")]
    for folder, name in zip(folders, names):
        data = json.loads((folder / "rank-0.json").read_text(encoding="utf-8"))
        validate_execution(plan, name, data)
        if data["record"] != dict(rank=0, steps=steps, scope="independent_pipeline"):
            raise ValueError("Missing independent training evidence")
    report.update(scope="independent_pipeline", observations=[], differences=[])
    with (folders[0] / "trace-0.jsonl").open() as first, (folders[1] / "trace-0.jsonl").open() as second:
        for step in range(1, steps + 1):
            left, right = (json.loads(stream.readline()) for stream in (first, second))
            for entry in (left, right):
                metrics = entry["metrics"]
                if plan["model"] in ("openwam_alpha", "fastwam"):
                    encoded = "encoded" if plan["model"] == "fastwam" else "model"
                    if not all(entry["inputs"].get(k) for k in ("sample", encoded)):
                        raise ValueError(f"Incomplete WAM inputs at step {step}")
                    if not all(math.isfinite(metrics[k]) for k in ("loss_video", "loss_action")):
                        raise ValueError(f"Invalid branch loss at step {step}")
                if (metrics["step"] != step or len(entry["sources"]) != 1 or not entry["inputs"]
                        or not entry["probes"] or not entry["rng"]
                        or not all(math.isfinite(metrics[k]) for k in ("loss", "grad_norm"))):
                    raise ValueError(f"Incomplete native trace at step {step}")
                if set(entry["sources"][0]) != {"episode", "frame"}:
                    raise ValueError("Missing episode/frame identity")
                for probe in entry["probes"].values():
                    if (not probe["grad"] or not probe["initial"] or not probe["delta"]
                            or not all(probe["moments"][k] for k in ("exp_avg", "exp_avg_sq"))):
                        raise ValueError("Missing gradient, parameter or optimizer samples")
            stats = {}
            row = dict(step=step, rank=0, errors=stats, sources=left["sources"], candidate_sources=right["sources"],
                       loss=left["metrics"]["loss"], candidate_loss=right["metrics"]["loss"],
                       grad_norm=left["metrics"]["grad_norm"], candidate_grad_norm=right["metrics"]["grad_norm"])
            for key in ("loss_video", "loss_action"):
                if key in left["metrics"] and key in right["metrics"]:
                    row[key] = left["metrics"][key]
                    row[f"candidate_{key}"] = right["metrics"][key]
            report["observations"].append(row)

            def check(key, a, b, exact=False):
                result = {"max_abs": 0.0}
                try:
                    _diff(a, b, key, result, 0 if exact else atol, 0 if exact else rtol)
                except ValueError as exc:
                    report["differences"].append(dict(step=step, field=key, reason=str(exc)))
                    # The first discrepancy is not the maximum over the whole tensor.
                    result["max_abs"] = None
                stats[key] = result

            for key in ("sources", "inputs", "rng", "metrics"):
                check(key, left[key], right[key], exact=key != "metrics")
            for key in ("shape", "dtype", "initial", "lr", "grad", "delta", "moments"):
                check(key, *({name: item[key] for name, item in entry["probes"].items()}
                             for entry in (left, right)),
                      exact=key in ("shape", "dtype", "lr") or (key == "initial" and step == 1))
            for entry in (left, right):
                if not any(any(p["delta"]) for p in entry["probes"].values()):
                    report["differences"].append(dict(step=step, field="delta", reason="No sampled update"))
        if first.read().strip() or second.read().strip():
            raise ValueError("Unexpected extra updates")
    if report["differences"]:
        report["status"] = "mismatch"
        error = report["differences"][0]
        raise ValueError(f"step {error['step']}: {error['reason']}")


def main() -> None:
    """Compare an upstream update with WorldTrainer or run a backend diagnostic."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-python", default=sys.executable)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--atol", type=float, default=0.0)
    parser.add_argument("--rtol", type=float, default=0.0)
    args = parser.parse_args()
    if min(args.steps, args.timeout) < 1 or any(k in os.environ for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK")):
        parser.error("Run once outside torchrun with positive steps and timeout")
    if any(not math.isfinite(x) or x < 0 for x in (args.atol, args.rtol)):
        parser.error("Tolerances must be finite and nonnegative")
    plan = yaml.safe_load(args.plan.read_text(encoding="utf-8"))
    validate_plan(plan)
    names = plan["implementations"]
    native = names == [REFERENCES.get(plan["model"], "").removesuffix("_step"), "torch"]
    if native:
        if plan["batch"]["micro"] != 1:
            parser.error("Independent diagnostic requires one sample per step")
    elif names == ["torch"] and plan["model"] == "smoke":
        names = ["torch", "torch"]
    elif names not in (["torch", "hyper"], [REFERENCES.get(plan["model"]), "torch"]):
        parser.error("Expected upstream step vs WorldTrainer, Torch vs Hyper, or smoke")
    plan["measurement"].update(warmup=0, repeats=1, updates=args.steps)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    report = dict(model=plan["model"], backends=names, steps=args.steps, atol=args.atol, rtol=args.rtol,
                  quality_verified=False, status="failed")
    try:
        for name in names:
            support(plan, name)
    except ValueError as exc:
        report.update(status="unsupported", reason=str(exc))
        (root / "accuracy.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        raise SystemExit(str(exc)) from exc
    try:
        for directory, name in zip(("reference", "candidate"), names):
            folder = root / directory
            folder.mkdir()
            python = args.reference_python if native and directory == "reference" else sys.executable
            launch_worker(python, name, root, folder, plan["hardware"]["devices"], args.timeout, True)
        if native:
            compare_native(plan, root, names, report, args.atol, args.rtol)
        else:
            report["status"] = "mismatch"
            report["observations"] = compare(plan, root, names, args.atol, args.rtol)
        report["status"] = "sampled_match"
    except (ValueError, RuntimeError, KeyError, TypeError, OSError, subprocess.TimeoutExpired) as exc:
        report["reason"] = str(exc)
    (root / "accuracy.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(report.get("reason", report["status"]))
    if report["status"] != "sampled_match":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
