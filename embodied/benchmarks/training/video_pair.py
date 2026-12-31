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

"""Common launch controls and per-update evidence for the two HF video comparisons."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import torch

from embodied.config import check_assets, load_config


FIELDS = ("step", "samples", "input_sha256", "tokens", "supervised", "lr", "loss", "grad_norm",
          "grad_sha256", "update_sha256")


def controls(args, manifest, source, rank=0):
    """Bind each candidate to a complete reference trajectory before starting the first step."""
    rows = None
    if args.reference:
        expected = dict(manifest, implementation="hf", source=source)
        control = json.loads((args.reference / "manifest.json").read_text())
        if not control.pop("run_id") or control != expected:
            raise ValueError("Video environment, source, assets or controls differ")
        rows = [json.loads(line) for line in (args.reference / "metrics.jsonl").read_text().splitlines()]
        if len(rows) != args.steps:
            raise ValueError("Incomplete reference trajectory")
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "manifest.json").write_text(json.dumps(dict(manifest, run_id=time.time_ns()), indent=2))
    return rows


def compare_work(reference, row):
    """Require identical inputs and learning rates even for performance-only comparisons."""
    for key in ("step", "samples", "input_sha256", "tokens", "supervised", "lr"):
        if reference[key] != row[key]:
            raise ValueError(f"DrivingSDK step {row['step']} differs in {key}")


def record(output, reference, row, traces, rank=0, *, sdk=False):
    """Check gradients and actual updates outside the timer. Only the SDK may differ numerically."""
    step = row["step"]
    if (not traces.isfinite().all() or not traces[:, 1].any()
            or not all(math.isfinite(row[k]) for k in ("loss", "lr", "grad_norm"))):
        raise ValueError(f"Invalid video metrics or probes at step {step}")
    for i, key in enumerate(("grad", "update")):
        row[key + "_sha256"] = hashlib.sha256(traces[:, i].numpy().tobytes()).hexdigest()
    if sdk:
        control = reference[step - 1]
        compare_work(control, row)
        if rank == 0:
            differences = [k for k in FIELDS if control[k] != row[k]]
            print("DrivingSDK", step, "delta_loss", row["loss"] - control["loss"], "differences", differences,
                  flush=True)
    if rank == 0:
        torch.save(traces, output / f"{step}.pt")
        with (output / "metrics.jsonl").open("a") as out:
            print(json.dumps(row, allow_nan=False), file=out)
        print(step, row["loss"], row["seconds"], flush=True)
    if reference is not None and not sdk:
        compare_step(reference[step - 1], row)


def compare_step(reference, candidate):
    """Apply zero tolerance to the full rank set immediately after the update."""
    for key in FIELDS:
        if reference[key] != candidate[key]:
            raise ValueError(f"Video step {candidate['step']} differs in {key}")


def parse_args(model, description, *, schedule=False):
    """Load the same standalone recipe for all implementations."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("implementation", choices=("hf", "world", "drivingsdk"))
    for key in ("pretrained", "data", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--steps", type=int, choices=(60, 100), default=100)
    args = parser.parse_args()
    if (args.reference is not None) != (args.implementation != "hf"):
        parser.error("Pass --reference for WorldTrainer and DrivingSDK only")
    settings = [f"pretrained={args.pretrained}", f"data.path={args.data}", "training.shuffle=false",
                f"training.steps={args.steps}"]
    if schedule:
        settings.append(f"model_args.schedule_steps={args.steps}")
    cfg = load_config(model, settings)
    check_assets(cfg)
    return args, cfg
