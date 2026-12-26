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

"""Build the single-device comparison panel from validated suite outputs."""

import argparse
import json
import re
from pathlib import Path

import yaml

from .metrics import summarize_repeats
from .report import validate_execution
from .runner import _check_work, support
from .suite import CONFIGS

TEMPLATE = Path(__file__).with_name("EmbodiedBench.html")
MODELS = ("pi05", "openwam_alpha", "fastwam", "cosmos3_edge")


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def measure(root: Path) -> tuple:
    """Validate the short-run gate, configuration, repetitions and identical native workload."""
    stage = root / "performance"
    plan = _read(stage / "plan.json")
    model = plan["model"]
    if model not in MODELS:
        raise ValueError(f"Unknown single-device panel model {model}")
    track = "reference" if plan["implementations"][0].endswith("_step") else "native"
    expected = yaml.safe_load((CONFIGS / track / f"{model}.yaml").read_text(encoding="utf-8"))
    expected["hardware"]["device"] = "npu"
    if plan != expected:
        raise ValueError(f"{model} does not match the Ascend panel plan")
    check = _read(root / "accuracy/accuracy.json")
    if (check["status"] != "sampled_match" or check.get("differences") or check["steps"] < 2
            or check["atol"] != 0 or check["rtol"] != 0 or check["model"] != model
            or check["backends"] != plan["implementations"]
            or [(row["rank"], row["step"]) for row in check["observations"]]
            != [(0, step) for step in range(1, check["steps"] + 1)]):
        raise ValueError(f"Incomplete or mismatched accuracy check for {model}")
    if track == "native" and (not check.get("inventory") or check.get("scope") != "independent_pipeline"):
        raise ValueError(f"Missing native inventory or independent pipeline for {model}")
    comparison = _read(stage / "comparison.json")
    _check_work(plan, stage, comparison)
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
        summary = summarize_repeats(plan, records["repeats"])
        if entry["statistics"] != summary["statistics"]:
            raise ValueError(f"Summary mismatch for {model} {name}")
        runs[key] = [[row["elapsed_s"], row["peak_allocated_bytes"]] for row in summary["runs"]]
    return model, track, dict(steps=check["steps"], runs=runs)


def main() -> None:
    """Keep the GR00T tables and replace all other tables with the requested runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="Model directories containing accuracy/ and performance/")
    parser.add_argument("--source", required=True, help="Date and revision displayed in the footer")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tables = {}
    for root in args.runs:
        model, track, item = measure(root)
        if track in tables.setdefault(model, {}):
            parser.error(f"Duplicate {track} results for {model}")
        tables[model][track] = dict(source=args.source, **item)
    html = TEMPLATE.read_text(encoding="utf-8")
    match = re.search(r"^const measured = (.*?);$", html, re.MULTILINE | re.DOTALL)
    data = json.dumps(tables, ensure_ascii=False, allow_nan=False, indent=2).replace("<", r"\u003c")
    args.output.write_text(html[:match.start(1)] + data + html[match.end(1):], encoding="utf-8")


if __name__ == "__main__":
    main()
