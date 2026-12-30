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

"""Build the training comparison panel from validated suite outputs."""

import argparse
import json
import re
from pathlib import Path

import yaml

from .metrics import summarize_repeats
from .official_evidence import measure_official
from .report import validate_execution, verified_summary
from .runner import _check_work, support
from .suite import CONFIGS, PUBLISH_STEPS

TEMPLATE = Path(__file__).with_name("EmbodiedBench.html")
MODELS = ("groot_n17", "pi05", "openwam_alpha", "fastwam", "cosmos3_edge")


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _check_nano_step(evidence):
    """Require all supervised inputs and the four samples from every trainable shard."""
    def valid_tensor(x):
        return bool(x.get("shape") and x.get("dtype") and re.fullmatch("[0-9a-f]{64}", x.get("sha256", "")))

    probes, inputs = evidence["probes"], evidence["inputs"]
    if (set(inputs) != {"video", "action", "text_token_ids"}
            or any(not valid_tensor(item[0][0]) for item in inputs.values())
            or inputs["video"][0][0]["shape"] != [3, 33, 544, 736]
            or inputs["action"][0][0]["shape"] != [33, 64]
            or set(evidence["metrics"]) != {"loss", "loss_video", "loss_action", "grad_norm"}
            or any(not 0 <= value < float("inf") for value in evidence["metrics"].values())
            or len(probes) != 410 or any(set(probe) != {"weight", "grad", "first", "second"}
                                       or not all(map(valid_tensor, probe.values())) for probe in probes.values())):
        raise ValueError("Incomplete DROID input, loss or optimizer probes")


def _nano(root: Path) -> tuple:
    """Recompute the eight-rank DROID result from all raw step and timing records."""
    plan = _read(root / "plan.json")
    names = ["cosmos_step", "worldtrainer"]
    if (plan["model"] != "cosmos3_nano" or plan["dataset"] != "cosmos3_droid" or plan["stage"] != "sft"
            or plan["seed"] != 42 or plan["implementations"] != names
            or plan["batch"] != {"global": 8, "accumulation": 1, "micro": 1}
            or plan["hardware"] != dict(device="npu", devices=8)
            or plan["parallel"] != dict(data_parallel_size=8, strategy="fsdp2")
            or plan["measurement"] != dict(mode="end_to_end_online", warmup=10, updates=50, repeats=3)):
        raise ValueError("Expected the complete eight-rank DROID panel plan")
    gate = _read(root / "accuracy/accuracy.json")
    if (gate["scope"] not in ("shared_executor", "independent") or gate["status"] != "sampled_match"
            or type(gate["steps"]) is not int or gate["steps"] < PUBLISH_STEPS
            or gate["atol"] != 0 or gate["rtol"] != 0 or not gate["environment"]["deterministic"]
            or gate.get("distinct_ranks") is not True):
        raise ValueError("Incomplete DROID accuracy check")
    signatures = {step: set() for step in range(1, gate["steps"] + 1)}
    for rank in range(8):
        for step in signatures:
            paths = [root / "accuracy" / name / f"rank-{rank}-step-{step}.json" for name in names]
            evidence = _read(paths[0])
            if (not all(evidence.get(field) for field in ("probes", "inputs", "metrics"))
                    or evidence.get("frequencies") != gate["environment"].get("frequencies")
                    or evidence != _read(paths[1])):
                raise ValueError(f"DROID divergence on rank {rank} step {step}")
            if gate["scope"] == "independent":
                _check_nano_step(evidence)
            batch = evidence["inputs"]
            signatures[step].add(json.dumps([batch["video"], batch["action"]], sort_keys=True))
    if any(len(keys) != 8 for keys in signatures.values()):
        raise ValueError("Repeated DROID windows across ranks")
    stage = root / "performance"
    comparison = _read(stage / "comparison.json")
    runs, work = {}, []
    for key, name in zip(("reference", "worldtrainer"), names):
        raw = [[_read(stage / str(i) / name / f"rank-{rank}.json") for rank in range(8)] for i in range(3)]
        for repeat in raw:
            for row in repeat:
                optimizer = row["optimizer"]
                if gate["scope"] == "independent" and (
                        optimizer["active"] != 410 or optimizer["groups"] != 2
                        or any(item["frames"] != 33 or item["pixels"] != 33 * 544 * 736
                               or item["action_steps"] != 32 or item["prompt_tokens"] <= 0 for item in row["work"])):
                    raise ValueError("Incomplete DROID optimizer or supervision")
                if (row["environment"] != gate["environment"] or optimizer["start"] != 10
                        or optimizer["end"] != 60 or optimizer["changed"] <= 0 or len(row["work"]) != 50):
                    raise ValueError("Unverified DROID update window")
            work.append([row["work"] for row in repeat])
        summary = summarize_repeats(plan, raw)
        if summary != comparison[name] or any(window != work[0] for window in work):
            raise ValueError("DROID measurements or supervision differ")
        runs[key] = [[row["elapsed_s"], row["peak_allocated_bytes"]] for row in summary["runs"]]
    track = "independent" if gate["scope"] == "independent" else "reference"
    return "cosmos3_nano", track, dict(steps=gate["steps"], runs=runs)


def measure(root: Path) -> tuple:
    """Validate the short-run gate, configuration, repetitions and identical native workload."""
    if (root / "reference/0/result.json").is_file():
        return measure_official(root)
    if (root / "plan.json").is_file():
        return _nano(root)
    stage = root / "performance"
    plan = _read(stage / "plan.json")
    model = plan["model"]
    if model not in MODELS:
        raise ValueError(f"Unknown single-device panel model {model}")
    track = "reference" if plan["implementations"][0].endswith("_step") else "native"
    recipe = "groot" if model == "groot_n17" else model
    expected = yaml.safe_load((CONFIGS / track / f"{recipe}.yaml").read_text(encoding="utf-8"))
    expected["hardware"]["device"] = "npu"
    if track == "native" and plan.get("lr_mode") == "controlled":
        expected["lr_mode"] = "controlled"
    tuning = {k: plan[k] for k in ("loader", "resident_encoders") if k in plan}
    expected.update(tuning)
    if plan != expected:
        raise ValueError(f"{model} does not match the Ascend panel plan")
    check = _read(root / "accuracy/accuracy.json")
    if (check["status"] != "sampled_match" or check.get("differences") or type(check["steps"]) is not int
            or check["steps"] < PUBLISH_STEPS
            or check["atol"] != 0 or check["rtol"] != 0 or check["model"] != model
            or check["backends"] != plan["implementations"]
            or [(row["rank"], row["step"]) for row in check["observations"]]
            != [(0, step) for step in range(1, check["steps"] + 1)]):
        raise ValueError(f"Incomplete or mismatched accuracy check for {model}")
    if track == "native" and (not check.get("inventory") or check.get("scope") != "independent_pipeline"):
        raise ValueError(f"Missing native inventory or independent pipeline for {model}")
    comparison = _read(stage / "comparison.json")
    spatial = bool(check.get("trajectory"))
    if spatial != ("spatial_schedule_sha256" in comparison["torch"].get("effective_config", {})):
        raise ValueError("Accuracy and timing must use the same Spatial sampling mode")
    if track == "native" and not spatial:
        raise ValueError("Native publication requires --spatial with an independent accuracy trajectory")
    diagnostic = root / "accuracy"
    window = dict(plan["measurement"], warmup=0, updates=check["steps"], repeats=1)
    if _read(diagnostic / "plan.json") != dict(plan, measurement=window):
        raise ValueError("Accuracy and timing plans differ")
    if spatial:
        from .trajectory_check import verify

        verified = verify(diagnostic, offline=True)
        if (verified["observations"] != check["observations"] or verified["inventory"] != check["inventory"]
                or verified.get("lr_mode") != check.get("lr_mode")):
            raise ValueError("Accuracy summary contradicts raw trajectory")
    else:
        from .accuracy import compare

        if compare(dict(plan, measurement=window), diagnostic, plan["implementations"], 0, 0) != check["observations"]:
            raise ValueError("Accuracy summary contradicts raw updates")
    _check_work(plan, stage, comparison, spatial=spatial)
    if spatial:
        with (diagnostic / "reference/trace-0.jsonl").open(encoding="utf-8") as stream:
            work = [json.loads(next(stream))["work"] for _ in range(60)][10:]
    runs = {}
    for key, name in zip(("reference", "worldtrainer"), plan["implementations"], strict=True):
        support(plan, name)
        entry = comparison[name]
        if entry["status"] != "measured" or (track == "native" and entry["inventory"] != check["inventory"]):
            raise ValueError(f"Unverified measurement for {model} {name}")
        records = _read(stage / name / "archive/records.json")
        if records["plan"] != plan or records["implementation"] != name:
            raise ValueError(f"Archive mismatch for {model} {name}")
        validate_execution(plan, name, records)
        if track == "native" and model not in ("pi05", "groot_n17") and records["environment"].get("deterministic") is not True:
            raise ValueError("Missing deterministic WAM timing evidence")
        if track == "native" and records["effective_config"].get("lr_mode") != check.get("lr_mode"):
            raise ValueError("Accuracy and timing must use the same learning-rate mode")
        if records["effective_config"] != entry.get("effective_config"):
            raise ValueError("Runtime configuration differs from comparison")
        if track == "native" and records.get("inventory") != check["inventory"]:
            raise ValueError("Archived assets differ from accuracy run")
        summary = verified_summary(plan, records["repeats"])
        if spatial and any(repeat[0]["work"] != work for repeat in records["repeats"]):
            raise ValueError("Timed work differs from the accuracy trajectory")
        if entry["statistics"] != summary["statistics"]:
            raise ValueError(f"Summary mismatch for {model} {name}")
        runs[key] = [[row["elapsed_s"], row["peak_allocated_bytes"]] for row in summary["runs"]]
    if spatial:
        timing = _read(stage / name / "0/schedule.json")
        accuracy = _read(diagnostic / "reference/schedule.json")
        if timing["held"] != accuracy["held"] or timing["indices"] != accuracy["indices"][:60]:
            raise ValueError("Timed sampling split differs from the accuracy trajectory")
        windows = timing["windows"]
        expected = [row["sources"] for row in check["observations"][:60]]
        if len(windows) != 60 or [[w] for w in windows] != expected:
            raise ValueError("Timed Spatial windows differ from the accuracy trajectory")
    return model, track, dict(steps=check["steps"], runs=runs, tuning=tuning)


def main() -> None:
    """Rebuild validated tracks, optionally keeping other results from the template."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="Model directories containing accuracy/ and performance/")
    parser.add_argument("--source", required=True, help="Date and revision displayed in the footer")
    parser.add_argument("--variant", help="Save a named native configuration alongside the original baseline")
    parser.add_argument("--merge", action="store_true", help="Keep other tracks from the template")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tables = {}
    for root in args.runs:
        model, track, item = measure(root)
        if args.variant is not None:
            if track != "native" or not args.variant.strip():
                parser.error("--variant requires a native measurement and a nonempty label")
            track = f"native/{args.variant.strip()}"
        if track in tables.setdefault(model, {}):
            parser.error(f"Duplicate {track} results for {model}")
        tables[model][track] = dict(source=args.source, **item)
    html = TEMPLATE.read_text(encoding="utf-8")
    match = re.search(r"^const measured = (.*?);$", html, re.MULTILINE | re.DOTALL)
    if args.merge:
        previous = json.loads(match.group(1))
        for model, tracks in tables.items():
            previous.setdefault(model, {}).update(tracks)
        tables = previous
    data = json.dumps(tables, ensure_ascii=False, allow_nan=False, indent=2).replace("<", r"\u003c")
    args.output.write_text(html[:match.start(1)] + data + html[match.end(1):], encoding="utf-8")


if __name__ == "__main__":
    main()
