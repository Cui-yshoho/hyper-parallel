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

"""Validate every rank and every update before reporting training-curve agreement."""

import json
import math
from pathlib import Path
from statistics import fmean

from .accuracy import _diff, _numerical_metrics


def same(left: object, right: object, field: str) -> None:
    """Report the first differing field without dumping large input records."""
    if type(left) is not type(right) or left != right:
        _diff(left, right, field, {"max_abs": 0.0})
        raise ValueError(f"{field}: inconsistent evidence")


def trend(values: list) -> dict:
    """Summarize the first and last quarters without assuming monotone stochastic losses."""
    if len(values) < 2 or not all(math.isfinite(v) for v in values):
        raise ValueError("Invalid loss history")
    length = max(1, len(values) // 4)
    head, tail = fmean(values[:length]), fmean(values[-length:])
    return dict(steps=len(values), first_mean=head, last_mean=tail, mean=fmean(values),
                minimum=min(values), maximum=max(values), change=tail - head)


def compare_curve(left: list, right: list, atol: float, rtol: float, failures: list | None = None) -> dict:
    """Compare per-step scalar errors, keeping all discrete evidence exact."""
    if len(left) != len(right) or not left:
        raise ValueError("Missing curve steps")
    differences = {}
    for a, b in zip(left, right):
        step = a["metrics"]["step"]
        same(a["batches"], b["batches"], f"step {step} inputs/RNG")
        x, y = _numerical_metrics(a["metrics"]), _numerical_metrics(b["metrics"])
        same(sorted(x), sorted(y), f"step {step} fields")
        for key, value in x.items():
            if key in ("loss", "loss_action", "loss_video", "grad_norm"):
                stats = differences.setdefault(key, {"max_abs": 0.0})
                try:
                    _diff(value, y[key], f"step {step} {key}", stats, atol, rtol)
                except ValueError as exc:
                    if failures is None:
                        raise
                    if not stats.get("first_difference"):
                        stats["first_difference"] = step
                        failures.append(str(exc))
            else:
                same(value, y[key], f"step {step} {key}")
    return differences


def _read(root, stage, rank):
    record = json.loads((root / stage / f"rank-{rank}.json").read_text())
    if record["stage"] != stage or record["rank"] != rank or record["size"] < 1:
        raise ValueError(f"Wrong evidence for {stage} rank {rank}")
    return record


def _curve(root, stage, rank, start, stop):
    rows = [json.loads(line) for line in (root / stage / f"curve-{rank}.jsonl").read_text().splitlines()]
    same([r["metrics"]["step"] for r in rows], list(range(start, stop + 1)), f"{stage} rank {rank} steps")
    return rows


def _validate_work(curves, plan, size, count_name):
    batch = plan["batch"]
    micro, accumulation = batch["micro"], batch["accumulation"]
    for rows in zip(*curves, strict=True):
        metrics = rows[0]["metrics"]
        step = metrics["step"]
        ids, total = [], 0
        for rank, row in enumerate(rows):
            same(metrics, row["metrics"], f"rank {rank} step {step} global metrics")
            if len(row["batches"]) != accumulation:
                raise ValueError(f"Wrong accumulation at step {step}")
            for offset, item in enumerate(row["batches"]):
                if not item["inputs"] or not item["rng"] or type(item["count"]) is not int or item["count"] < 0:
                    raise ValueError(f"Missing microbatch evidence at step {step}")
                total += item["count"]
                start = ((step - 1) * accumulation + offset) * len(rows) + rank
                ids.extend((start * micro + i) % size for i in range(micro))
        same(ids, metrics["window_ids"], f"step {step} windows")
        if total <= 0 or metrics[count_name] != total:
            raise ValueError(f"Incorrect global denominator at step {step}")
        if not all(math.isfinite(metrics[k]) for k in ("loss", "grad_norm")):
            raise ValueError(f"Nonfinite metric at step {step}")
        if plan["model"] in ("fastwam", "openwam_alpha", "cosmos3_edge"):
            if not all(math.isfinite(metrics[k]) for k in ("loss_video", "loss_action")):
                raise ValueError("Missing joint loss")


def _configuration(item, baseline, spec, backend):
    plan = spec["plan"]
    cfg = item["config"]
    expected = dict(baseline["config"])
    expected["distributed"] = dict(expected["distributed"], backend=backend, device=plan["hardware"]["device"])
    expected["training"] = dict(expected["training"], seed=plan["seed"], steps=spec["steps"], shuffle=False,
                                accumulation=plan["batch"]["accumulation"], micro_batch=plan["batch"]["micro"])
    expected["model"] = plan["model"]
    if "loader" in plan and item["stage"] != "reference":
        expected["loader"] = {**expected["loader"], **plan["loader"]}
    same(expected, cfg, item["stage"] + " effective configuration")
    same(item["size"], baseline["size"], item["stage"] + " dataset size")
    same(item["provenance"]["descriptor_sha256"], baseline["provenance"]["descriptor_sha256"],
         item["stage"] + " assets")
    for name, version in baseline["provenance"]["packages"].items():
        same(version, item["provenance"]["packages"][name], name + " implementation")


def _compare_state(left, right, label, failures):
    # Preserve independently verified gradient and curve results on a digest mismatch.
    for key in ("model", "moments", "rng", "step", "groups"):
        if not left[key] or not right[key]:
            raise ValueError(f"{label}: missing {key}")
        try:
            same(left[key], right[key], f"{label} {key}")
        except ValueError as exc:
            failures.append(str(exc))


def _verify_replay(root, backend, rank, baselines, spec, replay):
    tag = f"{backend} rank {rank}"
    steps, split = spec["steps"], spec["split"]
    reference = baselines[rank]
    run = _read(root, backend, rank)
    resume = _read(root, backend + "-resume", rank)
    _configuration(run, baselines[0], spec, backend)
    same(run["config"], resume["config"], tag + " resume configuration")
    same(run["provenance"], resume["provenance"], tag + " resume provenance")
    same(run["size"], resume["size"], tag + " resume dataset size")
    same(run["count_name"], resume["count_name"], tag + " resume denominator")
    full = _curve(root, backend, rank, 1, steps)
    tail = _curve(root, backend + "-resume", rank, split + 1, steps)
    same(reference["batches"], full[0]["batches"], tag + " unsharded inputs/RNG")
    same(reference["counts"][rank], [v["count"] for v in full[0]["batches"]], tag + " supervision")
    _compare_state(run["boundary"], resume["boundary"], tag + " restored state", replay["restore"])
    deviations = []
    compare_curve(full[split:], tail, 0, 0, deviations)
    replay["curve"].extend(f"{tag} replay {item}" for item in deviations)
    _compare_state(run["final"], resume["final"], tag + " replayed state", replay["final"])
    for key, expected_step in (("boundary", split), ("final", steps)):
        state = run[key]
        if state["step"] != expected_step or not state["moments"] or not state["model"]:
            raise ValueError(tag + " incomplete " + key)
        if not state["rng"] or not state["groups"] or any(len(v) != 2 for v in state["moments"].values()):
            raise ValueError(tag + " incomplete " + key)
    if run["boundary"]["model"] == run["final"]["model"]:
        raise ValueError(tag + " no weight change after checkpoint")
    if len(run["checks"]) != spec["plan"]["batch"]["accumulation"]:
        raise ValueError(tag + " incomplete gradient checks")
    return full, run


def evaluate(root: Path, spec: dict) -> dict:
    """Verify boundary state, replayed suffix, terminal state and cross-backend curves."""
    plan, steps, split = spec["plan"], spec["steps"], spec["split"]
    n = plan["hardware"]["devices"]
    baselines = [_read(root, "reference", i) for i in range(n)]
    for item in baselines:
        _configuration(item, baselines[0], spec, "torch")
        same(item["counts"], baselines[0]["counts"], "reference counts")
    results, errors, failures = {}, {}, []
    gradient_ok = True
    anchors = {}
    for backend in plan["implementations"]:
        curves, gradients = [], []
        replay_errors = dict(restore=[], curve=[], final=[])
        for rank in range(n):
            tag = f"{backend} rank {rank}"
            full, run = _verify_replay(root, backend, rank, baselines, spec, replay_errors)
            for i, check in enumerate(run["checks"], 1):
                if check["elements"] < 0 or not math.isfinite(check["max_abs"]) or check["max_abs"] < 0:
                    raise ValueError(tag + " invalid gradient evidence")
                if check["mismatches"]:
                    gradient_ok = False
                    failures.append(f"{tag} microbatch {i}: {check['first']}")
            if curves:
                same(count_name, run["count_name"], tag + " denominator")
            else:
                count_name = run["count_name"]
            gradients.append(run["checks"])
            if rank in anchors:
                base, record = anchors[rank]
                deviations = []
                errors[str(rank)] = compare_curve(base, full, spec["atol"], spec["rtol"], deviations)
                failures.extend(f"{tag} cross-backend {item}" for item in deviations)
                same(record["count_name"], run["count_name"], tag + " cross-backend denominator")
                same([v["elements"] for v in record["checks"]], [v["elements"] for v in run["checks"]],
                     tag + " active gradient size")
                for key in ("boundary", "final"):
                    _compare_state(record[key], run[key], f"{tag} cross-backend {key}", failures)
            else:
                anchors[rank] = full, run
            curves.append(full)
        _validate_work(curves, plan, baselines[0]["size"], count_name)
        for column in zip(*gradients, strict=True):
            if sum(item["elements"] for item in column) <= 0:
                raise ValueError("No gradient evidence")
        summaries = {key: trend([row["metrics"][key] for row in curves[0]])
                     for key in ("loss", "loss_video", "loss_action", "grad_norm") if key in curves[0][0]["metrics"]}
        if spec["target"] is not None and summaries["loss"]["last_mean"] > spec["target"]:
            failures.append(f"{backend}: target loss not reached")
        for issues in replay_errors.values():
            failures.extend(issues)
        results[backend] = dict(gradient_prefixes=gradients, replay_steps=steps - split,
                                replay_verified=not any(replay_errors.values()),
                                replay={k: not v for k, v in replay_errors.items()}, curves=summaries)
    return dict(status="mismatch" if failures else "matched", backends=results, differences=failures,
                cross_backend_errors=errors, target=spec["target"], reduction_verified=n > 1 and gradient_ok,
                deterministic=spec.get("deterministic", False),
                target_met=None if spec["target"] is None else all(
                    v["curves"]["loss"]["last_mean"] <= spec["target"] for v in results.values()),
                accumulation=plan["batch"]["accumulation"], global_batch=plan["batch"]["global"])
