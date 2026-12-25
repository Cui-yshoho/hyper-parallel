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

"""Run the packaged comparisons sequentially and report only observed values."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import yaml

MODELS = ("groot", "pi05", "openwam_alpha", "fastwam")
CONFIGS = Path(__file__).with_name("configs")


def _run(module, plan, output, options, filename):
    command = [sys.executable, "-m", f"benchmarks.training.{module}", str(plan), "--output", str(output), *options]
    with (output.parent / f"{module}.log").open("x", encoding="utf-8") as stream:
        process = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False)
    path = output / filename
    if not path.is_file():
        return {"status": "failed", "reason": f"Exit {process.returncode}, see {module}.log"}
    return json.loads(path.read_text(encoding="utf-8"))


def _rows(plan, check, performance):
    for name in plan["implementations"]:
        entry = performance.get(name, {})
        if (check.get("inventory") and entry.get("status") == "measured"
                and entry.get("inventory") != check["inventory"]):
            entry = dict(status="inconclusive", reason="Assets changed after accuracy check")
        stats = entry.get("statistics", {})
        matched = plan["implementations"][0].endswith("_step")
        native = plan["implementations"][0] in ("lerobot", "openwam", "fastwam")
        label = "WorldTrainer" if (matched or native) and name == "torch" else name
        scope = "matched_update" if matched else "native_loop" if native else "backend"
        row = dict(model=plan["model"], implementation=label, scope=scope,
                   device=plan["hardware"]["device"], devices=plan["hardware"]["devices"],
                   global_batch=plan["batch"]["global"], accuracy=check["status"],
                   performance=entry.get("status", performance.get("status", "not_run")),
                   reason=check.get("reason") or entry.get("reason") or performance.get("reason", ""))
        prefix = "" if name == plan["implementations"][0] else "candidate_"
        observations = [v for v in check.get("observations", []) if v["rank"] == 0]
        last = observations[-1] if observations else {}
        for metric in ("loss", "loss_video", "loss_action", "grad_norm"):
            row[f"last_{metric}"] = last.get(prefix + metric, "")
        first = next(iter(check.get("differences", [])), {})
        row["first_difference_step"] = first.get("step", "")
        row["first_difference_field"] = first.get("field", "")
        divergence = next((v for v in observations if v["step"] == first.get("step")), {})
        source = next(iter(divergence.get(prefix + "sources", [])), {})
        for key in ("episode", "frame"):
            row[f"first_difference_{key}"] = source.get(key, "")
        for key in ("metrics", "grad", "delta", "moments"):
            values = [v["errors"].get(key, {}).get("max_abs") for v in check.get("observations", [])]
            row[f"{key}_max_abs"] = max(values, default="") if None not in values else ""
        for field in ("median", "minimum", "maximum"):
            row["samples_per_s_" + field] = stats.get("samples_per_s", {}).get(field, "")
        for kind in ("allocated", "reserved"):
            row[f"peak_{kind}_bytes"] = stats.get(f"peak_{kind}_bytes", {}).get("maximum", "")
        yield row


def main() -> None:
    """Run diagnostics first. A failed comparison blocks timing only for that model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=(*MODELS, "smoke"), default=MODELS)
    parser.add_argument("--track", choices=("reference", "native", "backends"), default="native")
    parser.add_argument("--phase", choices=("accuracy", "performance", "both"), default="both")
    parser.add_argument("--device", choices=("cuda", "npu"))
    parser.add_argument("--reference-python", default=sys.executable, help="Native trainer interpreter")
    parser.add_argument("--atol", type=float, default=0.0)
    parser.add_argument("--rtol", type=float, default=0.0)
    parser.add_argument("--steps", type=int, default=2, help="Untimed diagnostic updates")
    parser.add_argument("--timeout", type=int, default=3600, help="Seconds per worker launch")
    args = parser.parse_args()
    if len(set(args.models)) != len(args.models) or min(args.steps, args.timeout) <= 0:
        parser.error("Models must be unique and timeouts and steps positive")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    failed = False
    with (root / "results.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = None
        for model in args.models:
            configs = CONFIGS / args.track if args.track != "backends" and model != "smoke" else CONFIGS
            plan = configs / f"{model}.yaml"
            folder = root / model
            folder.mkdir()
            if args.device and model != "smoke":
                config = yaml.safe_load(plan.read_text(encoding="utf-8"))
                config["hardware"]["device"] = args.device
                plan = folder / "plan.yaml"
                plan.write_text(yaml.safe_dump(config), encoding="utf-8")
            timeout = ["--timeout", str(args.timeout)]
            check = {"status": "not_run"}
            performance = {}
            if args.phase != "performance":
                options = [*timeout, "--steps", str(args.steps), "--rtol", str(args.rtol),
                           "--atol", str(args.atol), "--reference-python", args.reference_python]
                check = _run("accuracy", plan, folder / "accuracy", options, "accuracy.json")
            if check["status"] not in ("not_run", "sampled_match"):
                failed = True
            elif args.phase != "accuracy":
                performance = _run("runner", plan, folder / "performance",
                                   [*timeout, "--reference-python", args.reference_python], "comparison.json")
            for row in _rows(yaml.safe_load(plan.read_text(encoding="utf-8")), check, performance):
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                print(row["model"], row["implementation"], row["accuracy"], row["performance"], flush=True)
                if args.phase != "accuracy" and row["performance"] != "measured":
                    failed = True
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
