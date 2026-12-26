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

"""Check unsharded gradients, FSDP accumulation, restart and loss curves outside timed runs."""

import argparse
import json
import math
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

from .curves import evaluate
from .metrics import validate_plan
from .runner import _launch, support


def configure(plan: dict, steps: int, split: int, accumulation: int, atol: float, rtol: float,
              grad_atol: float, grad_rtol: float, target: float | None = None) -> dict:
    """Resolve the diagnostic workload and validate its backend contract."""
    validate_plan(plan)
    if plan["implementations"] not in (["torch", "hyper"], ["torch"]):
        raise ValueError("Use a WorldTrainer backend plan")
    if not 0 < split < steps or steps < 2 or accumulation < 2:
        raise ValueError("Require 0 < split < steps and at least two microbatches")
    if any(not math.isfinite(x) or x < 0 for x in (atol, rtol, grad_atol, grad_rtol)):
        raise ValueError("Expected finite nonnegative tolerances")
    if target is not None and not math.isfinite(target):
        raise ValueError("Invalid target loss")
    for name in plan["implementations"]:
        support(plan, name)
    batch = plan["batch"]
    batch["accumulation"] = accumulation
    batch["global"] = batch["micro"] * accumulation * plan["hardware"]["devices"]
    plan["measurement"].update(warmup=0, updates=steps, repeats=1)
    validate_plan(plan)
    return dict(plan=plan, steps=steps, split=split, atol=atol, rtol=rtol, grad_atol=grad_atol,
                grad_rtol=grad_rtol, target=target)


def launch(root: Path, spec: dict, stage: str, timeout: int) -> None:
    """Launch one isolated worker group and retain the exact invocation."""
    folder = root / stage
    folder.mkdir()
    command = [sys.executable]
    size = spec["plan"]["hardware"]["devices"]
    if size > 1:
        command += ["-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={size}"]
    command += ["-m", "benchmarks.training.continuity_worker", str(root / "spec.json"), stage, str(folder)]
    (folder / "command.txt").write_text(shlex.join(command) + "\n")
    print(stage, flush=True)
    _launch(command, folder, timeout)


def deterministic_mode(plan: dict, requested: bool | None) -> bool:
    """NPU Conv3D weight gradients can vary even for repeated identical inputs."""
    if requested is not None:
        return requested
    return plan["hardware"]["device"] == "npu" and plan["model"] in ("openwam_alpha", "fastwam", "cosmos3_edge")


def main() -> None:
    """Execute a new trial and retain its evidence even on failure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, help="Parent directory for transient gradients and checkpoints")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--split", type=int)
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction,
                        help="Require deterministic algorithms (default on for NPU WAM continuity checks)")
    parser.add_argument("--accumulation", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--target", type=float, help="Optional upper limit on final quarter mean loss")
    for name in ("atol", "rtol", "grad-atol", "grad-rtol"):
        parser.add_argument("--" + name, type=float, default=0.0)
    args = parser.parse_args()
    if args.timeout <= 0 or any(key in os.environ for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK")):
        parser.error("Run outside torchrun with a positive timeout")
    plan = yaml.safe_load(args.plan.read_text())
    split = args.split if args.split is not None else args.steps // 2
    spec = configure(plan, args.steps, split, args.accumulation, args.atol, args.rtol, args.grad_atol,
                     args.grad_rtol, args.target)
    spec["deterministic"] = deterministic_mode(plan, args.deterministic)
    root = args.output.resolve()
    root.mkdir(parents=True)
    (root / "command.txt").write_text(shlex.join([sys.executable, "-m", "benchmarks.training.continuity",
                                                 *sys.argv[1:]]) + "\n")
    report = dict(status="failed", quality_verified=False)
    try:
        with tempfile.TemporaryDirectory(dir=args.scratch or root, prefix="continuity-") as scratch:
            spec["scratch"] = str(Path(scratch).resolve())
            (root / "spec.json").write_text(json.dumps(spec, indent=2))
            launch(root, spec, "reference", args.timeout)
            for backend in plan["implementations"]:
                launch(root, spec, backend, args.timeout)
                launch(root, spec, backend + "-resume", args.timeout)
            try:
                report.update(evaluate(root, spec))
            except ValueError as exc:
                report.update(status="mismatch", reason=str(exc))
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as exc:
        report["reason"] = str(exc)
    finally:
        (root / "continuity.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report.get("reason", report["status"]))
    if report["status"] != "matched":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
