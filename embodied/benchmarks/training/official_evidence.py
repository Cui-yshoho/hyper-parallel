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

"""Validate shared-input official model evidence without loading accelerator libraries."""

import hashlib
import json
import math
from pathlib import Path

from .metrics import summarize_repeats


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verified_capture(root: Path) -> tuple:
    """Recheck the first 100 paired updates before publishing or timing the first 60."""
    gate = _read(root / "accuracy.json")
    plan = _read(root / "plan.json")
    target = {"groot_n17": "isaac", "pi05": "openpi"}[plan["model"]]
    if (gate["scope"] != "shared_model_inputs" or gate["status"] != "sampled_match"
            or gate["steps"] < 100 or gate["steps"] != plan["measurement"]["updates"]
            or plan["stage"] != "sft" or plan["dataset"] != "libero_spatial"
            or plan["parallel"] != dict(strategy="single", data_parallel_size=1)
            or gate["atol"] != 0 or gate["rtol"] != 0 or gate["model"] != plan["model"]
            or plan["implementations"] != [target, "torch"] or target != gate["upstream"]
            or plan["seed"] != 42 or plan["hardware"] != dict(device="npu", devices=1)
            or plan["batch"] != {"micro": 1, "accumulation": 1, "global": 1}):
        raise ValueError("Expected a verified single-NPU official capture")

    def matched_state(file):
        candidate, reference = [_read(root / side / file) for side in ("candidate", "reference")]
        if any(candidate[key] != reference[key] for key in ("values", "frozen")):
            raise ValueError(f"Divergent parameters in {file}")
        return reference

    initial, final = matched_state("initial.json"), matched_state("checkpoint-100.json")
    if (not initial["values"] or not initial["frozen"] or final["values"] == initial["values"]
            or final["frozen"] != initial["frozen"] or final["values"].keys() != initial["values"].keys()):
        raise ValueError("Unexpected trainable or frozen state after 100 updates")
    rows = []
    with (root / "candidate/trace-0.jsonl").open() as left, (root / "reference/trace.jsonl").open() as right:
        for step in range(1, 101):
            candidate_line, reference_line = left.readline(), right.readline()
            if not candidate_line or not reference_line:
                raise ValueError(f"Missing official evidence at step {step}")
            row, ref = json.loads(candidate_line), json.loads(reference_line)
            if (row["metrics"]["step"] != step or ref["step"] != step or ref["errors"]
                    or not math.isfinite(ref["loss"]) or row["metrics"]["loss"] != ref["loss"]
                    or row["rng"]["draws"] != ref["draws"]
                    or any(not ref["probes"][k].get("sha256") or row["probes"][k] != ref["probes"][k] for k in
                           ("before", "grad", "after", "delta", "exp_avg", "exp_avg_sq"))):
                raise ValueError(f"Unverified update at step {step}")
            rows.append(row)
    plan["measurement"] = dict(mode="preloaded", warmup=10, updates=50, repeats=3)
    return gate, plan, rows[:60]


def measure_official(root: Path) -> tuple:
    """Verify both sets of raw repeats against the same accuracy traces and batches."""
    capture = root / "accuracy"
    gate, plan, rows = verified_capture(capture)
    inputs = [hashlib.sha256((capture / "batches" / f"{i + 1}.pt").read_bytes()).hexdigest()
              for i in range(len(rows))]
    losses = [row["metrics"]["loss"] for row in rows]
    probes = {key: rows[-1]["probes"][key] for key in ("grad", "after", "exp_avg", "exp_avg_sq")}
    runs = {}
    for side in ("reference", "worldtrainer"):
        records = []
        for index in range(3):
            folder = root / side / str(index)
            result = _read(folder / "result.json")
            if (result["side"] != side or result["repeat"] != index or result["gate"] != gate
                    or result["plan"] != plan or result["inputs"] != inputs
                    or result["losses"] != losses or result["probes"] != probes
                    or _read(folder / "initial.json") != _read(capture / "reference/initial.json")):
                raise ValueError(f"Official replay mismatch on {side} repeat {index}")
            records.append([result["record"]])
        summary = summarize_repeats(plan, records)
        runs[side] = [[row["elapsed_s"], row["peak_allocated_bytes"]] for row in summary["runs"]]
    return plan["model"], "official", dict(steps=100, commit=gate["commit"], runs=runs)
