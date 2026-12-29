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

PUBLISH_STEPS = 100
MODELS = ("groot", "pi05", "openwam_alpha", "fastwam", "cosmos3_edge")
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
            fallback = last.get("reference_loss", "") if metric == "loss" else ""
            row[f"last_{metric}"] = last.get(prefix + metric, fallback)
        first = next(iter(check.get("differences", [])), {})
        row["first_difference_step"] = first.get("step", "")
        row["first_difference_field"] = first.get("field", "")
        divergence = next((v for v in observations if v["step"] == first.get("step")), {})
        source = next(iter(divergence.get(prefix + "sources", [])), {})
        for key in ("episode", "frame"):
            row[f"first_difference_{key}"] = source.get(key, "")
        for key in ("metrics", "grad", "delta", "moments"):
            values = [v.get("errors", {}).get(key, {}).get("max_abs") for v in check.get("observations", [])]
            row[f"{key}_max_abs"] = max(values, default="") if None not in values else ""
        for field in ("median", "minimum", "maximum"):
            row["samples_per_s_" + field] = stats.get("samples_per_s", {}).get(field, "")
        for kind in ("allocated", "reserved"):
            row[f"peak_{kind}_bytes"] = stats.get(f"peak_{kind}_bytes", {}).get("maximum", "")
        yield row


def _continuity_rows(plan, result):
    for name in plan["implementations"]:
        run = result.get("backends", {}).get(name, {})
        summaries = run.get("curves", {})
        gradients = [v["max_abs"] for rank in run.get("gradient_prefixes", []) for v in rank]
        errors = result.get("cross_backend_errors", {}).get("0", {})
        row = dict(model=plan["model"], implementation=name, accuracy=result["status"], performance="not_run",
                   reason=result.get("reason") or " | ".join(result.get("differences", [])),
                   device=plan["hardware"]["device"], devices=plan["hardware"]["devices"],
                   deterministic=result.get("deterministic", False),
                   reduction_verified=result.get("reduction_verified", ""), target=result.get("target"),
                   target_met=result.get("target_met"), global_batch=result.get("global_batch", ""),
                   accumulation=result.get("accumulation", ""), replay_steps=run.get("replay_steps", ""),
                   replay_verified=run.get("replay_verified", ""), grad_max_abs=max(gradients, default=""),
                   steps=summaries.get("loss", {}).get("steps", ""))
        for section in ("restore", "curve", "final"):
            row[f"replay_{section}"] = run.get("replay", {}).get(section, "")
        for metric in ("loss", "loss_action", "loss_video", "grad_norm"):
            for key in ("first_mean", "last_mean"):
                row[f"{metric}_{key}"] = summaries.get(metric, {}).get(key, "")
            row[f"{metric}_max_abs"] = errors.get(metric, {}).get("max_abs", "")
        yield row


def main() -> None:
    """Run diagnostics first. A failed comparison blocks timing only for that model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=(*MODELS, "smoke"), default=MODELS)
    parser.add_argument("--track", choices=("reference", "native", "backends"), default="native")
    parser.add_argument("--spatial", action="store_true", help="Pair native Spatial accuracy and timing")
    parser.add_argument("--loader", type=yaml.safe_load, help="WorldTrainer loader mapping in YAML")
    parser.add_argument("--resident-encoders", nargs="+", choices=("text_encoder", "vae"))
    parser.add_argument("--phase", choices=("accuracy", "performance", "both", "continuity"), default="both")
    parser.add_argument("--device", choices=("cuda", "npu"))
    parser.add_argument("--reference-python", default=sys.executable, help="Native trainer interpreter")
    parser.add_argument("--atol", type=float, default=0.0)
    parser.add_argument("--rtol", type=float, default=0.0)
    parser.add_argument("--steps", type=int, help="Untimed updates (Spatial 100, continuity 32, smoke check 2)")
    parser.add_argument("--timeout", type=int, default=3600, help="Seconds per worker launch")
    parser.add_argument("--split", type=int)
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction,
                        help="Require deterministic algorithms (default on for NPU WAM continuity checks)")
    parser.add_argument("--accumulation", type=int)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--target", type=float)
    parser.add_argument("--grad-atol", type=float)
    parser.add_argument("--grad-rtol", type=float)
    args = parser.parse_args()
    continuity = args.phase == "continuity"
    if args.steps is None:
        args.steps = 32 if continuity else PUBLISH_STEPS if args.spatial else 2
    if args.spatial and args.steps < PUBLISH_STEPS and args.phase == "both":
        parser.error("Use --phase accuracy for short Spatial diagnostics, or run at least 100 steps")
    if args.spatial and (args.track != "native" or args.device != "npu" or args.atol or args.rtol
                         or not set(args.models) <= {"pi05", "fastwam", "openwam_alpha", "cosmos3_edge"}):
        parser.error("--spatial requires --device npu and native Spatial models at zero tolerance")
    if args.resident_encoders:
        from embodied.config import validate_residency

        for model in args.models:
            validate_residency(model, args.resident_encoders)
    extra = []
    if args.deterministic is not None:
        extra.append("--deterministic" if args.deterministic else "--no-deterministic")
    for key in ("split", "accumulation", "scratch", "target", "grad_atol", "grad_rtol"):
        if getattr(args, key) is not None:
            extra.extend(["--" + key.replace("_", "-"), str(getattr(args, key))])
    if (continuity and args.track != "backends") or (extra and not continuity):
        parser.error("Continuity options require --track backends --phase continuity")
    if args.target is not None and len(args.models) != 1:
        parser.error("Set a target for one model at a time")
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
            if (args.device and model != "smoke") or args.loader is not None or args.resident_encoders:
                config = yaml.safe_load(plan.read_text(encoding="utf-8"))
                if args.device and model != "smoke":
                    config["hardware"]["device"] = args.device
                if args.loader is not None:
                    config["loader"] = args.loader
                if args.resident_encoders:
                    config["resident_encoders"] = args.resident_encoders
                plan = folder / "plan.yaml"
                plan.write_text(yaml.safe_dump(config), encoding="utf-8")
            timeout = ["--timeout", str(args.timeout)]
            check = {"status": "not_run"}
            performance = {}
            if args.phase != "performance":
                options = [*timeout, "--steps", str(args.steps), "--rtol", str(args.rtol),
                           "--atol", str(args.atol)]
                if continuity:
                    check = _run("continuity", plan, folder / "continuity", options + extra, "continuity.json")
                else:
                    options.extend(["--reference-python", args.reference_python])
                    if args.spatial:
                        options.append("--trajectory")
                    check = _run("accuracy", plan, folder / "accuracy", options, "accuracy.json")
            accepted = ("matched",) if continuity else ("not_run", "sampled_match")
            if check["status"] not in accepted:
                failed = True
            elif args.phase in ("performance", "both"):
                performance = _run("runner", plan, folder / "performance",
                                   [*timeout, "--reference-python", args.reference_python]
                                   + (["--spatial"] if args.spatial else []), "comparison.json")
            config = yaml.safe_load(plan.read_text(encoding="utf-8"))
            rows = _continuity_rows(config, check) if continuity else _rows(config, check, performance)
            for row in rows:
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                print(row["model"], row["implementation"], row["accuracy"], row["performance"], flush=True)
                if args.phase in ("performance", "both") and row["performance"] != "measured":
                    failed = True
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
