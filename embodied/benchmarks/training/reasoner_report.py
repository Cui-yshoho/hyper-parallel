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

"""Validate VideoPhy-2 update evidence and publish only comparable measurements."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

import torch

from .reasoner import NVIDIA, SDK_DIFF, WORLD_BASE, world_source
from .suite import PUBLISH_STEPS


MODEL = "cosmos3_reasoner_edge"
SDK = "7a93fc026bce5949a2263d1cc341968486dcfa61"
WORK = ("step", "sample", "input_sha256", "tokens", "supervised")
NUMERICS = ("loss", "grad_norm", "grad_sha256", "update_sha256")


def read_run(path: Path, role: str, steps: int) -> tuple[dict, list]:
    """Verify provenance, finite trajectories and actual updates for every expected step."""
    manifest = json.loads((path / "manifest.json").read_text())
    rows = [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]
    source = manifest["source"]
    expected = WORLD_BASE if role == "world" else NVIDIA
    patch = SDK_DIFF if role == "drivingsdk" else hashlib.sha256(b"").hexdigest()
    known = source.get("commit") == expected and source.get("diff_sha256") == patch
    if role == "world" and source.get("implementation") == "embodied":
        known = source.get("sha256") == world_source()["sha256"]
    cfg = manifest["config"]
    train = cfg["training"]
    if (manifest["implementation"] != role or not known
            or not manifest["deterministic"] or not manifest["assets"].get("meta.json")
            or not manifest["assets"].get("model.safetensors.index.json") or manifest["warmup"] != 10
            or cfg["model"] != MODEL or train["steps"] != steps or len(rows) != steps
            or train["seed"] != 1993 or train["max_grad_norm"] != 1.0
            or cfg["distributed"]["device"] != "npu" or cfg["loader"]["num_workers"] != 0
            or train["micro_batch"] != 1 or train["accumulation"] != 1 or train["shuffle"]
            or cfg["model_args"] != {"lr": 1e-6, "schedule_steps": steps}):
        raise ValueError(f"Invalid Reasoner run: {path}")
    if len({row["sample"] for row in rows}) != steps:
        raise ValueError("The benchmark requires distinct dialogs")
    for step, row in enumerate(rows, 1):
        offset = step - 1
        factor = (0.05 + 0.19 * offset if offset < 5
                  else 0.1 + 0.45 * (1 + math.cos(math.pi * (offset - 5) / (steps - 5))))
        if not math.isclose(row["lr"], 1e-6 * factor, rel_tol=1e-12):
            raise ValueError(f"Unexpected learning rate at {path} step {step}")
        if (row["step"] != step or not re.fullmatch("[0-9a-f]{64}", row["input_sha256"])
                or not 0 < row["supervised"] <= row["tokens"] or not math.isfinite(row["loss"])
                or any(not 0 < row[k] < math.inf for k in ("lr", "seconds", "peak_mib", "grad_norm"))):
            raise ValueError(f"Invalid evidence at {path} step {step}")
        probes = torch.load(path / f"{step}.pt", map_location="cpu", weights_only=True)
        for key in ("grad", "update"):
            probe = probes[key]
            if (probe.shape != (3200,) or probe.dtype != torch.float32
                    or not probe.isfinite().all() or not probe.any()):
                raise ValueError(f"Invalid {key} at {path} step {step}")
            row[f"{key}_sha256"] = hashlib.sha256(probe.numpy().tobytes()).hexdigest()
    metadata = {key: manifest[key] for key in ("device", "torch_version", "assets", "config")}
    return metadata, rows


def compare(left: list, right: list, *, sdk: bool = False) -> list[float]:
    """Require equal work and LR. Only DrivingSDK may differ numerically."""
    delta = []
    for reference, other in zip(left, right, strict=True):
        for field in (*WORK, "lr", *(() if sdk else NUMERICS)):
            if reference[field] != other[field]:
                raise ValueError(f"Step {reference['step']} mismatch in {field}")
        delta.append(other["loss"] - reference["loss"])
    return delta


def report(accuracy: Path, repeats: list[Path], *, with_sdk: bool = True) -> dict:
    """Verify the pair and, when requested, the patched runs against the same controls."""
    if len(repeats) != 3 or len({p.resolve() for p in repeats}) != 3:
        raise ValueError("Need three separate measurement directories")
    base, control = read_run(accuracy / "nvidia", "nvidia", PUBLISH_STEPS)
    world, check = read_run(accuracy / "world", "world", PUBLISH_STEPS)
    if base != world:
        raise ValueError("Accuracy controls differ")
    compare(control, check)
    runs = {"nvidia": [], "world": []}
    if with_sdk:
        sdk_env, sdk_rows = read_run(accuracy / "drivingsdk", "drivingsdk", PUBLISH_STEPS)
        if base != sdk_env:
            raise ValueError("DrivingSDK accuracy controls differ")
        sdk_delta = compare(control, sdk_rows, sdk=True)
        runs["drivingsdk"] = []
    first = {}
    previous = None
    seen = set()
    for directory in repeats:
        for role, windows in runs.items():
            run = (directory / role).resolve()
            if run in seen:
                raise ValueError("Duplicate measurement run")
            seen.add(run)
            env, rows = read_run(run, role, 60)
            if previous is not None and previous != env:
                raise ValueError("Measurement configurations differ")
            previous = env
            if any(base[k] != env[k] for k in ("device", "torch_version")):
                raise ValueError("Runtime differs from accuracy check")
            if ({k: v for k, v in base["assets"].items() if k != "meta.json"}
                    != {k: v for k, v in env["assets"].items() if k != "meta.json"}):
                raise ValueError("Weights or processor differ from accuracy check")
            if any(a[k] != b[k] for a, b in zip(control[:60], rows, strict=True) for k in WORK):
                raise ValueError("Measurement work differs from accuracy check")
            compare(first.setdefault(role, rows), rows)
            timed = rows[10:]
            windows.append([sum(r["seconds"] for r in timed), int(max(r["peak_mib"] for r in timed) * 2**20)])
    compare(first["nvidia"], first["world"])
    if not with_sdk:
        return dict(steps=PUBLISH_STEPS, runs=runs)
    delta = compare(first["nvidia"], first["drivingsdk"], sdk=True)
    accuracy_sdk = dict(max_abs=max(map(abs, sdk_delta)), mean_signed=statistics.mean(sdk_delta),
                        first_diff=next((i for i, x in enumerate(sdk_delta, 1) if x != 0), None))
    return dict(steps=PUBLISH_STEPS, runs=runs, sdk_accuracy=accuracy_sdk,
                max_abs=max(map(abs, delta)), mean_signed=statistics.mean(delta),
                first_diff=next((i for i, x in enumerate(delta, 1) if x != 0), None))


def publish(path: Path, results: dict, source: str) -> None:
    """Merge this independent task into the offline panel without altering action baselines."""
    html = path.read_text(encoding="utf-8")
    runs = results["runs"]
    pair = {"reference": runs["nvidia"], "worldtrainer": runs["world"]}
    item = dict(source=source, runs=pair, steps=results["steps"])
    sdk = None
    if "drivingsdk" in runs:
        sdk = dict(source=source, baseline=pair, track="reference", commit=SDK, runs=runs["drivingsdk"],
                   max_abs=results["max_abs"], first_diff=results["first_diff"], mean_signed=results["mean_signed"])
    for key, value in (("measured", {"reference": item}), ("driving", sdk)):
        match = re.search(rf"^const {key} = (.*?);$", html, re.MULTILINE | re.DOTALL)
        entries = json.loads(match.group(1))
        if value is None:
            entries.pop(MODEL, None)
        else:
            entries[MODEL] = value
        data = json.dumps(entries, ensure_ascii=False, allow_nan=False, indent=2).replace("<", r"\u003c")
        html = html[:match.start(1)] + data + html[match.end(1):]
    path.write_text(html, encoding="utf-8")


def main() -> None:
    """Print the evidence summary and optionally update a local HTML panel."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("accuracy", type=Path)
    parser.add_argument("repeats", nargs=3, type=Path)
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--source")
    parser.add_argument("--pair-only", action="store_true", help="Validate NVIDIA and WorldTrainer without DrivingSDK")
    args = parser.parse_args()
    results = report(args.accuracy, args.repeats, with_sdk=not args.pair_only)
    if args.panel:
        if not args.source:
            parser.error("--panel requires --source")
        publish(args.panel, results, args.source)
    print(json.dumps(results, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
