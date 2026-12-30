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
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import yaml

from .metrics import validate_plan
from .evidence import Inconclusive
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


def _full(left, right, step, atol, rtol):
    """Never infer agreement of large tensors from agreement of their samples."""
    for key, item in left.items():
        other = right[key]
        a, b = item["full"], other["full"]
        if a == b:
            continue
        if step == 1 and a["before"] != b["before"]:
            raise ValueError(f"initial.{key}: full tensor differs")
        if not (atol or rtol):
            field = next(k for k in a if a[k] != b.get(k))
            raise ValueError(f"{field}.{key}: full tensor differs")
        if math.prod(item["shape"]) > len(item["initial"]):
            raise Inconclusive(f"{key}: digest differs outside verified tolerance coverage")


def _align_names(left, right):
    """Allow only a unique, bit-identical rename with all update evidence preserved."""
    missing = left.keys() - right.keys()
    extra = right.keys() - left.keys()
    if len(missing) != len(extra):
        raise ValueError("Different optimized parameter counts")
    for name in sorted(missing):
        aliases = [alias for alias in extra if left[name] == right[alias]]
        if len(aliases) != 1:
            raise Inconclusive(f"Cannot establish unique parameter mapping for {name}")
        alias = aliases[0]
        right[name] = right.pop(alias)
        extra.remove(alias)


def _numerical_metrics(metrics):
    """Preserve per-rank work and rank identity, excluding host timing jitter from accuracy."""
    if "data_by_rank" not in metrics:
        return metrics
    return {**metrics, "data_by_rank": [{k: v for k, v in row.items() if not k.endswith("_host_ms")}
                                        for row in metrics["data_by_rank"]]}


def compare_step(ref: dict, other: dict, atol: float, rtol: float) -> dict:
    """Keep identifiers, masks, counts, frozen values and starting weights exact."""
    stats = {key: {"max_abs": 0.0} for key in ("metrics", "grad", "delta", "moments")}
    exact = {"max_abs": 0.0}
    _diff(ref["batches"], other["batches"], "batches", exact)
    _diff(ref["rng"], other["rng"], "forward_rng", exact)
    _diff(ref["frozen"], other["frozen"], "frozen", exact)
    _diff(_numerical_metrics(ref["metrics"]), _numerical_metrics(other["metrics"]),
          "metrics", stats["metrics"], atol, rtol)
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
    _full(ref["probes"], other["probes"], ref["metrics"]["step"], atol, rtol)
    return stats


def compare(plan: dict, root: Path, names: list[str], atol: float, rtol: float) -> list:
    """Read one rank and one step at a time, and stop at the first invalid observation."""
    results = []
    steps = plan["measurement"]["updates"]
    matched_loader = "loader" in plan and names[0].endswith("_step")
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
            if "resident_encoders" in plan and names[0].endswith("_step"):
                if recipe.pop("resident_encoders") != data["effective_config"]["resident_encoders"]:
                    raise ValueError("Encoder residency evidence mismatch")
            if matched_loader:
                # Validate each reader independently, then compare its actual samples and inputs.
                if recipe.pop("loader") != data["effective_config"]["loader"]:
                    raise ValueError("Loader evidence differs from the resolved recipe")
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
                    if matched_loader and plan["loader"].get("async_h2d"):
                        # Only WorldTrainer has a copy stream. The reference uses synchronous transfers.
                        if pair[1]["metrics"].pop("async_h2d_bytes") < 0:
                            raise ValueError("Invalid asynchronous transfer size")
                    stats = compare_step(*pair, atol, rtol)
                    for key, probe in pair[0]["probes"].items():
                        if probe["grad"] is not None and set(probe["moments"]) != {"exp_avg", "exp_avg_sq"}:
                            raise ValueError(f"Missing Adam moments for {key}")
                except Inconclusive:
                    raise
                except (KeyError, ValueError, TypeError) as exc:
                    raise ValueError(f"rank {rank}, step {step}: {exc}") from exc
                probes = pair[0]["probes"]
                results.append(dict(rank=rank, step=step, loss=pair[0]["metrics"]["loss"],
                                    grad_norm=pair[0]["metrics"]["grad_norm"], errors=stats,
                                    candidate_loss=pair[1]["metrics"]["loss"],
                                    candidate_grad_norm=pair[1]["metrics"]["grad_norm"],
                                    gradient_samples=sum(len(p["grad"] or []) for p in probes.values()),
                                    changed_samples=sum(p["full"]["before"] != p["full"]["after"] for p in probes.values())))
            if first.read().strip() or second.read().strip():
                raise ValueError("Unexpected extra updates")
    if not any(row["gradient_samples"] and row["changed_samples"] for row in results):
        raise ValueError("No sampled gradient and parameter update observed")
    return results


def _trace_digest(path):
    """Check long diagnostic traces without loading a whole run into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.digest()


def compare_native_step(plan, step, left, right, report, previous, samples, atol, rtol):
    """Validate one completed trace pair, retaining each implementation's parameter history."""
    if report.get("trajectory"):
        from .trajectory_check import compare_update

        return compare_update(plan, step, left, right, report)
    for role, entry in zip(("reference", "candidate"), (left, right)):
        if entry["role"] != role:
            raise ValueError("Trace is from the wrong implementation role")
        for name, probe in entry["probes"].items():
            if name in samples.get(role, {}) and samples[role][name] != probe["initial"]:
                raise ValueError(f"{role}: inconsistent initial sample at step {step}")
            if set(probe["full"]) != {"before", "after", "grad", "moments"}:
                raise ValueError("Incomplete tensor evidence")
        samples[role] = {n: p["final"] for n, p in entry["probes"].items()}
        current = {n: p["full"]["before"] for n, p in entry["probes"].items()}
        current.update(entry["inactive"])
        if role in previous and current != previous[role]:
            raise ValueError(f"{role}: inconsistent parameter history at step {step}")
        previous[role] = {n: p["full"]["after"] for n, p in entry["probes"].items()}
        previous[role].update(entry["inactive"])
        metrics = entry["metrics"]
        if plan["model"] in ("openwam_alpha", "fastwam", "cosmos3_edge"):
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
            if (type(probe["lr"]) not in (float, int) or not math.isfinite(probe["lr"]) or probe["lr"] < 0
                    or not probe["grad"] or not probe["initial"] or not probe["delta"]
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

    for key in ("sources", "inputs", "work", "rng", "frozen", "inactive", "metrics"):
        check(key, left[key], right[key], exact=key not in ("metrics", "inputs"))
    if "pre_clip" in left or "pre_clip" in right:
        def gradients(entry):
            return {k: v["norm"] if atol or rtol else v for k, v in entry.get("pre_clip", {}).items()}

        check("pre_clip", gradients(left), gradients(right))
    _align_names(left["probes"], right["probes"])
    for key in ("shape", "dtype", "initial", "lr", "grad", "delta", "moments", "final"):
        check(key, *({name: item[key] for name, item in entry["probes"].items()}
                     for entry in (left, right)),
              exact=key in ("shape", "dtype", "lr") or (key == "initial" and step == 1))
    if not report["differences"]:
        try:
            _full(left["probes"], right["probes"], step, atol, rtol)
        except Inconclusive:
            raise
        except ValueError as exc:
            report["differences"].append(dict(step=step, field="full", reason=str(exc)))
    # Adam can advance its moments at zero LR. Check the entire observation window
    # for a real update, and never count movement of a zero-rate group as progress.
    for entry in (left, right):
        for probe in entry["probes"].values():
            if probe["full"]["before"] != probe["full"]["after"]:
                if probe["lr"] == 0:
                    raise ValueError(f"Weight changed at zero learning rate on step {step}")
                row[entry["role"] + "_updated"] = True


def native_progress(plan, root, report, atol, rtol):
    """Poll flushed pairs without letting either worker read the other implementation's trace."""
    paths = [root / role / "trace-0.jsonl" for role in ("reference", "candidate")]
    offsets = [0, 0]
    previous, samples = {}, {}
    report.update(scope="independent_pipeline", observations=[], differences=[])

    def poll():
        if not all(path.is_file() for path in paths):
            return
        with paths[0].open("rb") as first, paths[1].open("rb") as second:
            first.seek(offsets[0])
            second.seek(offsets[1])
            while True:
                # The reference can be many steps ahead. Avoid re-reading its large
                # tensor record every second while waiting for the candidate.
                right = second.readline()
                if not right.endswith(b"\n"):
                    return
                left = first.readline()
                if not left.endswith(b"\n"):
                    return
                step = len(report["observations"]) + 1
                compare_native_step(plan, step, json.loads(left), json.loads(right), report,
                                    previous, samples, atol, rtol)
                offsets[:] = first.tell(), second.tell()
                row = report["observations"][-1]
                with (root / "progress.jsonl").open("a", encoding="utf-8") as log:
                    print(json.dumps(dict(row, differences=report["differences"]), allow_nan=False), file=log)
                if report["differences"]:
                    report["status"] = "mismatch"
                    raise ValueError(f"step {step}: {report['differences'][0]['reason']}")

    return poll


def compare_native(plan, root, names, report, atol, rtol):
    """Compare independently observed updates, retaining both losses even on an input mismatch."""
    steps = plan["measurement"]["updates"]
    folders = [root / part for part in ("reference", "candidate")]
    modes = set()
    for folder, name in zip(folders, names):
        data = json.loads((folder / "rank-0.json").read_text(encoding="utf-8"))
        validate_execution(plan, name, data)
        modes.add(data["effective_config"].get("lr_mode"))
        if data["record"] != dict(rank=0, steps=steps, scope="independent_pipeline"):
            raise ValueError("Missing independent training evidence")
    if modes != {None}:
        if modes != {plan.get("lr_mode", "controlled")}:
            raise ValueError("Mismatched learning-rate modes")
        report["lr_mode"] = modes.pop()
    report.update(scope="independent_pipeline", observations=[], differences=[])
    previous, samples = {}, {}
    with (folders[0] / "trace-0.jsonl").open() as first, (folders[1] / "trace-0.jsonl").open() as second:
        for step in range(1, steps + 1):
            left, right = (json.loads(stream.readline()) for stream in (first, second))
            compare_native_step(plan, step, left, right, report, previous, samples, atol, rtol)
        if first.read().strip() or second.read().strip():
            raise ValueError("Unexpected extra updates")
    if report["differences"]:
        report["status"] = "mismatch"
        error = report["differences"][0]
        raise ValueError(f"step {error['step']}: {error['reason']}")
    if report.get("trajectory"):
        from .trajectory_check import verify_states

        verify_states(root, report)
    elif not all(any(row.get(role + "_updated") for row in report["observations"])
                 for role in ("reference", "candidate")):
        raise Inconclusive("No weight change in diagnostic window")


def verify_quantiles(inventory):
    """LeRobot uses dataset statistics while the recipe reads a dedicated export."""
    candidates = {Path(p).name: Path(p) for p in inventory if Path(p).parent.name == "meta"}
    if not {"stats.json", "pi05_stats.json"} <= candidates.keys():
        raise Inconclusive("Missing π0.5 normalization statistics")
    stats = [json.loads(candidates[k].read_text()) for k in ("stats.json", "pi05_stats.json")]
    for field in ("action", "observation.state"):
        for key in ("q01", "q99"):
            a, b = (s.get(field, {}).get(key) for s in stats)
            if not a or not b or a != b:
                raise Inconclusive(f"Check π0.5 normalization statistics: {field}.{key}")


def main() -> None:
    """Compare an upstream update with WorldTrainer or run a backend diagnostic."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-python", default=sys.executable)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--fastwam-self-test", action="store_true",
                        help="Public Fast-WAM numerical check only, ineligible for strict publication")
    parser.add_argument("--trajectory", action="store_true", help="Use distinct Spatial windows and full endpoints")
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
    if args.fastwam_self_test and (not args.trajectory or plan["model"] != "fastwam"
                                  or args.steps not in (4, 16) or plan.get("lr_mode", "controlled") != "controlled"):
        parser.error("Fast-WAM self-test requires a controlled 4 or 16 step Fast-WAM trajectory")
    if args.trajectory and (not native or args.atol or args.rtol or plan["hardware"]["device"] != "npu"):
        parser.error("Trajectory checks require native single-NPU training and exact comparisons")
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
    if args.fastwam_self_test:
        report["fastwam_self_test"] = True
    if native:
        report["lr_mode"] = plan.get("lr_mode", "controlled")
    if args.trajectory:
        report["trajectory"] = True
    try:
        for name in names:
            support(plan, name)
    except ValueError as exc:
        report.update(status="unsupported", reason=str(exc))
        (root / "accuracy.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        raise SystemExit(str(exc)) from exc
    try:
        sealed = {}
        inventories = []
        for directory, name in zip(("reference", "candidate"), names):
            folder = root / directory
            folder.mkdir()
            python = args.reference_python if native and directory == "reference" else sys.executable
            progress = None
            if native and directory == "candidate":
                progress = native_progress(plan, root, report, args.atol, args.rtol)
            launch_worker(python, name, root, folder, plan["hardware"]["devices"], args.timeout, True,
                          progress=progress, trajectory=args.trajectory)
            for path, expected in sealed.items():
                if _trace_digest(path) != expected:
                    raise ValueError("Reference evidence changed during candidate run")
            if directory == "reference":
                sealed = {p: _trace_digest(p) for p in folder.glob("*.json*")}
            if native:
                data = json.loads((folder / "rank-0.json").read_text())
                if data["insufficient"]:
                    raise Inconclusive(f"{name}: {data['insufficient']}")
                inventories.append(data["inventory"])
        if native:
            if plan["model"] == "pi05":
                verify_quantiles(inventories[0])
            if not inventories[0] or inventories[0] != inventories[1]:
                raise Inconclusive("Asset inventory changed between implementations")
            report["inventory"] = {k: dict(size=v["size"], mtime_ns=v["mtime_ns"])
                                   for k, v in inventories[0].items()}
            compare_native(plan, root, names, report, args.atol, args.rtol)
        else:
            report["status"] = "mismatch"
            report["observations"] = compare(plan, root, names, args.atol, args.rtol)
        report["status"] = "self_test_pass" if args.fastwam_self_test else "sampled_match"
    except Inconclusive as exc:
        report.update(status="inconclusive", reason=str(exc))
    except (ValueError, RuntimeError, KeyError, TypeError, OSError, subprocess.TimeoutExpired) as exc:
        report["reason"] = str(exc)
    (root / "accuracy.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(report.get("reason", report["status"]))
    if report["status"] not in ("sampled_match", "self_test_pass"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
