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

"""Validate sampled updates and complete checkpoints from independent LIBERO workers."""

import argparse
import json
import math
from pathlib import Path

from .metrics import validate_plan, validate_spatial_schedule
from .runner import support


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare_update(plan, step, left, right, report):
    """Keep structural checks exact. Hashes cannot establish a magnitude of numerical error."""
    for role, row in zip(("reference", "candidate"), (left, right)):
        metrics, probes, draws = row["metrics"], row["probes"], row["rng"]["draws"]
        wam = plan["model"] in ("openwam_alpha", "fastwam", "cosmos3_edge")
        losses = {"loss", "grad_norm"} | ({"loss_action", "loss_video"} if wam else set())
        if (row["role"] != role or metrics["step"] != step or len(row["sources"]) != 1
                or set(row["sources"][0]) != {"episode", "frame"} or not row["inputs"]
                or not row["work"] or min(row["work"].values()) < 1
                or not all(math.isfinite(metrics[k]) for k in losses)
                or any(len(draws[k]) < (2 if wam else 1) for k in ("noise", "time"))
                or not all(probes[k].get("sha256") for k in
                           ("before", "grad", "after", "delta", "exp_avg", "exp_avg_sq"))
                or not probes["rates"] or any(type(rate) not in (float, int) or not math.isfinite(rate) or rate < 0
                                              for rate in probes["rates"])
                or row["parameters"] < 1 or len(probes["lr"]) != row["parameters"]):
            raise ValueError(f"Incomplete {role} evidence at step {step}")
        if wam and (not row["inputs"].get("sample")
                    or not row["inputs"].get("encoded" if plan["model"] == "fastwam" else "model")):
            raise ValueError(f"Incomplete WAM evidence at step {step}")
        if not any(probes["rates"]) and probes["before"] != probes["after"]:
            raise ValueError(f"Weight changed at zero learning rate on step {step}")
    a, b = left["metrics"]["loss"], right["metrics"]["loss"]
    report["observations"].append(dict(step=step, rank=0, sources=left["sources"], reference_loss=a,
                                       candidate_loss=b, signed_loss_delta=b - a, parameters=left["parameters"],
                                       rates=left["probes"]["rates"], candidate_rates=right["probes"]["rates"]))
    if report.get("fastwam_self_test"):
        from .fastwam_gate import check_update

        check_update(step, left, right, report)
        return
    for key in ("sources", "inputs", "rng", "work", "parameters", "metrics", "probes"):
        if left[key] != right[key]:
            detail = key
            if isinstance(left[key], dict):
                fields = set(left[key]) | set(right[key])
                detail += "." + ",".join(sorted(k for k in fields if left[key].get(k) != right[key].get(k)))
            report["differences"].append(dict(step=step, reason=f"{detail} differs"))


def verify_states(root, report):
    """Verify exact endpoint hashes and that held-out episodes never entered training."""
    def common(name):
        first, second = (_read(root / side / name) for side in ("reference", "candidate"))
        if first != second:
            raise ValueError(f"Different {name}")
        return first

    initial = common("initial.json")
    schedule = common("schedule.json")
    steps = report["steps"]
    rows = report["observations"]
    validate_spatial_schedule(schedule, steps)
    if len(rows) != steps or [row["sources"][0] for row in rows] != schedule["windows"]:
        raise ValueError("Invalid Spatial window schedule")
    if not any(any(row["rates"]) for row in rows):
        raise ValueError("No positive learning rate in the trajectory")
    names = set(initial["trainable"])
    if not names or names != set(initial["values"]) or any(row["parameters"] != len(names) for row in rows):
        raise ValueError("Inconsistent trainable parameter coverage")
    report["full_checkpoints"] = sorted({min(steps, 100), steps})
    for step in report["full_checkpoints"]:
        filename = f"checkpoint-{step}.json"
        states = ([_read(root / side / filename) for side in ("reference", "candidate")]
                  if report.get("fastwam_self_test") else [common(filename)])
        should_update = any(any(row["rates"]) for row in rows[:step])
        for state in states:
            if (set(state["values"]) != names or state["frozen"] != initial["frozen"]
                    or (state["values"] != initial["values"]) != should_update):
                raise ValueError(f"Invalid model state at step {step}")
    report["parameters"] = dict(trainable=len(names), frozen=len(initial["frozen"]))
    report["max_abs_loss_delta"] = max(abs(row["signed_loss_delta"]) for row in rows)
    report["mean_signed_loss_delta"] = math.fsum(row["signed_loss_delta"] for row in rows) / steps


def verify(root: Path, *, offline=False):
    """Recompute the verdict from a completed pair, including native asset and execution metadata."""
    from .accuracy import compare_native, verify_quantiles

    plan = _read(root / "plan.json")
    validate_plan(plan)
    names = plan["implementations"]
    if (names[0] not in ("lerobot", "fastwam", "openwam") or names[1:] != ["torch"]
            or plan["batch"]["global"] != 1 or plan["measurement"]["warmup"]):
        raise ValueError("Expected a single-device native diagnostic pair")
    for name in names:
        support(plan, name)
    records = [_read(root / side / "rank-0.json") for side in ("reference", "candidate")]
    if any(r["insufficient"] or not r["inventory"] for r in records):
        raise ValueError("Missing input or asset evidence")
    if records[0]["inventory"] != records[1]["inventory"]:
        raise ValueError("Asset inventory changed")
    if plan["model"] == "pi05" and not offline:
        verify_quantiles(records[0]["inventory"])
    if plan["hardware"]["device"] == "npu" and plan["model"] in ("fastwam", "openwam_alpha", "cosmos3_edge"):
        if not all(r["environment"].get("deterministic") is True for r in records):
            raise ValueError("Deterministic WAM execution required")
    report = dict(model=plan["model"], backends=names, steps=plan["measurement"]["updates"],
                  trajectory=True, atol=0, rtol=0, quality_verified=False)
    compare_native(plan, root, names, report, 0, 0)
    report["inventory"] = {path: dict(size=item["size"], mtime_ns=item["mtime_ns"])
                           for path, item in records[0]["inventory"].items()}
    report["status"] = "sampled_match"
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.root), allow_nan=False, indent=2))
