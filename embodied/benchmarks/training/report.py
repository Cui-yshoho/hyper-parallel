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

"""Validate a plan or archive one implementation's measured windows.

Run from embodied/ with Python 3.10+ and PyYAML:
    python -m benchmarks.training.report benchmarks/training/configs/groot.yaml
    python -m benchmarks.training.report plan.yaml --records run.json --output results/run-001

The input JSON contains implementation, plan (the actual measurement plan),
environment (versions, hardware), assets (weights, dataset revisions),
effective_config (native training options), command and repeats. Each repeat
is a list of measure_rank results in arbitrary rank order. Supply independent
runs with fresh state. Do not include secrets in the command or config.
"""

import argparse
import json
from pathlib import Path

import yaml

from .metrics import summarize_repeats, validate_plan


def validate_execution(plan: dict, name: str, payload: dict) -> None:
    """Reject contradictory runtime evidence before aggregating any samples."""
    device = plan["hardware"].get("device")
    strategy = plan["parallel"].get("strategy")
    batch = plan["batch"]
    window = plan["measurement"]
    if not device or payload["environment"].get("device") != device:
        raise ValueError("Runtime device mismatch")
    expected = dict(model=plan["model"], backend=name, devices=plan["hardware"]["devices"],
                    strategy=strategy, seed=plan.get("seed"), global_batch=batch["global"],
                    micro=batch["micro"], accumulation=batch["accumulation"],
                    steps=window["updates"] + window["warmup"])
    if name in ("torch", "hyper") or name.endswith("_step"):
        resident = [] if name.endswith("_step") else plan.get("resident_encoders", [])
        if payload["effective_config"].get("resident_encoders", []) != resident:
            raise ValueError("Encoder residency differs from plan")
    if "lr_mode" in plan:
        expected["lr_mode"] = plan["lr_mode"]
    if ("loader" in plan or "loader" in payload["effective_config"]) and (
            name in ("torch", "hyper") or name.endswith("_step")):
        from embodied.config import resolve_loader

        expected["loader"] = resolve_loader({} if name.endswith("_step") else plan.get("loader", {}), device)
        resolve_loader(payload["effective_config"].get("loader"), device)
    for key, value in expected.items():
        actual = payload["effective_config"].get(key)
        if value is None or type(actual) is not type(value) or actual != value:
            raise ValueError(f"Runtime {key} mismatch: expected {value!r}, got {actual!r}")


def verified_summary(plan, repeats):
    """Apply the same optimizer and supervision checks at collection and publication."""
    result = summarize_repeats(plan, repeats)
    window = plan["measurement"]
    fields = {
        "fastwam": {"valid_frames", "valid_action_steps"},
        "openwam_alpha": {"valid_frames", "valid_action_elements"},
        "cosmos3_edge": {"valid_frames", "valid_action_elements"},
        "pi05": {"action_steps"},
    }.get(plan["model"], {"valid_action_elements"})
    for records in repeats:
        for record in records:
            proof = record.get("optimizer")
            if (not isinstance(proof, dict) or any(type(proof.get(key)) is not int for key in
                                                   ("start", "end", "active", "groups", "changed"))
                    or proof["start"] != window["warmup"]
                    or proof["end"] != window["warmup"] + window["updates"]
                    or not 1 <= proof["groups"] <= proof["active"]
                    or not 0 <= proof["changed"] <= proof["active"]):
                raise ValueError("Invalid optimizer evidence")
            work = record.get("work")
            if (not isinstance(work, list) or len(work) != window["updates"]
                    or any(not isinstance(row, dict) or set(row) != fields or
                           any(type(v) is not int or v < 0 for v in row.values()) for row in work)):
                raise ValueError("Invalid supervision evidence")
        if not any(r["optimizer"]["changed"] for r in records):
            raise ValueError("No optimizer weight change in measured window")
        for rows in zip(*(r["work"] for r in records), strict=True):
            if any(sum(row[k] for row in rows) <= 0 for k in fields):
                raise ValueError("Missing global supervision in measured update")
    return result


def archive(source: str, raw: str, output: Path) -> dict:
    """Validate and preserve one performance observation without overwriting earlier runs."""
    plan = yaml.safe_load(source)
    validate_plan(plan)
    payload = json.loads(raw)
    if not isinstance(payload, dict) or payload.get("plan") != plan:
        raise ValueError("Recorded plan differs from requested plan")
    name = payload.get("implementation")
    if name not in plan["implementations"]:
        raise ValueError("Implementation not requested")
    for key in ("environment", "assets", "effective_config"):
        if not isinstance(payload.get(key), dict) or not payload[key]:
            raise ValueError(f"Missing {key}")
    if not isinstance(payload.get("command"), str) or not payload["command"].strip():
        raise ValueError("Missing command")
    validate_execution(plan, name, payload)
    result = verified_summary(plan, payload.get("repeats"))
    result.update(implementation=name, model=plan["model"], mode=plan["measurement"]["mode"],
                  quality_verified=False)
    summary = json.dumps(result, indent=2, allow_nan=False)
    output.mkdir(parents=True, exist_ok=False)
    (output / "plan.yaml").write_text(source, encoding="utf-8")
    (output / "records.json").write_text(raw, encoding="utf-8")
    (output / "summary.json").write_text(summary + "\n", encoding="utf-8")
    return result


def main() -> None:
    """Check measurement settings or archive a single implementation."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--records", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (args.records is None) != (args.output is None):
        parser.error("Supply --records and --output together")
    try:
        source = args.plan.read_text(encoding="utf-8")
        if args.records is None:
            validate_plan(yaml.safe_load(source))
            print("Measurement settings valid. Backend support and training quality are unverified.")
            return
        result = archive(source, args.records.read_text(encoding="utf-8"), args.output)
        print(json.dumps(result["statistics"], indent=2))
    except (ValueError, OSError, yaml.YAMLError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
