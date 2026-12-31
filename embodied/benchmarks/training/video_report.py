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

"""Verify independent video SFT runs before adding their paired measurements to EmbodiedBench."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

import torch

from . import generator, nano_reasoner
from .reasoner import NVIDIA, SDK_DIFF, WORLD_BASE
from .reasoner_report import SDK
from .suite import PUBLISH_STEPS
from .video_pair import compare_step, compare_work

TASKS = {task.MODEL: task for task in (generator, nano_reasoner)}
WORK = ("step", "samples", "input_sha256", "tokens", "supervised")


def validate_row(row, path, step, steps, nano):
    """Check the scheduled learning rate and both measured probes on every rank."""
    size = 8 if nano else 1
    lr = 1e-5
    if nano:
        i = step - 1
        factor = 0.19 * i + 0.05 if i < 5 else 0.55 + 0.45 * math.cos((i - 5) / (steps - 5) * math.pi)
        lr = 1e-6 * factor
    if (row["step"] != step or not math.isclose(row["lr"], lr, rel_tol=1e-13)
            or any(len(row[k]) != size for k in WORK[1:])
            or not all(row["samples"]) or min(row["tokens"] + row["supervised"]) <= 0
            or any(not re.fullmatch("[0-9a-f]{64}", x) for x in row["input_sha256"])
            or not all(0 < row[k] < math.inf for k in ("loss", "grad_norm", "seconds", "peak_bytes"))):
        raise ValueError(f"Invalid {path} metrics at step {step}")
    probes = torch.load(path / f"{step}.pt", weights_only=True, map_location="cpu")
    if (probes.shape != (size, 2, 1024 if nano else 2240) or probes.dtype != torch.float32
            or not probes.isfinite().all() or not probes[:, 1].any()):
        raise ValueError(f"Invalid {path} probe at step {step}")
    for i, key in enumerate(("grad_sha256", "update_sha256")):
        if hashlib.sha256(probes[:, i].numpy().tobytes()).hexdigest() != row[key]:
            raise ValueError(f"Invalid {path} {key} at step {step}")


def read_run(path, task, role, steps, seen):
    """Validate the run, returning controls independent of implementation and schedule length."""
    env = json.loads((path / "manifest.json").read_text())
    rows = [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]
    cfg = env["config"]
    train = cfg["training"]
    nano = task is nano_reasoner
    upstream = WORLD_BASE if nano else generator.DIFFUSERS
    source = task.candidate_source() if role == "world" else upstream
    if role == "drivingsdk":
        if not isinstance(env["source"], dict) or not env["source"].get("path"):
            raise ValueError("Missing DrivingSDK checkout")
        source = dict(path=env["source"]["path"], commit=NVIDIA, diff_sha256=SDK_DIFF)
    assets = env["assets"]
    identity = env.pop("run_id")
    if (identity in seen or not identity or env.pop("source") != source or env.pop("implementation") != role
            or env["devices"] != (8 if nano else 1) or env["deterministic"] is not True
            or not env["torch"] or not env["device"] or cfg["model"] != task.MODEL
            or cfg["distributed"] != dict(backend="torch", device="npu", strategy="fsdp2")
            or cfg["loader"]["num_workers"] or cfg["loader"]["async_h2d"]
            or train.pop("steps") != steps or len(rows) != steps or train["shuffle"]
            or train["accumulation"] != 1 or train["micro_batch"] != 1
            or train["seed"] != (1993 if nano else 42) or train["max_grad_norm"] != (1. if nano else 0.1)):
        raise ValueError(f"Unexpected training controls at {path}")
    seen.add(identity)
    args = cfg["model_args"]
    if nano:
        valid = (args.pop("schedule_steps") == steps and args == dict(lr=1e-6)
                 and env["transformers"] == "4.57.1" and assets.get("meta.json")
                 and assets.get("model.safetensors.index.json"))
    else:
        valid = (args == dict(lr=1e-5, frames=9, height=192, width=320)
                 and env["diffusers"] == upstream and env["trainable"] and assets.get("metadata.jsonl")
                 and assets.get("transformer/diffusion_pytorch_model.safetensors.index.json"))
    if not valid or len({s for row in rows for s in row["samples"]}) != steps * env["devices"]:
        raise ValueError(f"Unexpected assets, recipe or repeated samples at {path}")
    for step, row in enumerate(rows, 1):
        validate_row(row, path, step, steps, nano)
    return env, rows


def sdk_deltas(reference, rows):
    """Summarize numerical differences without assigning an accuracy verdict."""
    deltas = [b["loss"] - a["loss"] for a, b in zip(reference, rows, strict=True)]
    return dict(max_abs=max(map(abs, deltas)), mean_signed=statistics.mean(deltas),
                first_diff=next((i for i, delta in enumerate(deltas, 1) if delta), None))


def report(root, task, drivingsdk=None):
    """Compare 100 exact updates and three independent 10 + 50 step runs, in order."""
    seen = set()
    runs = dict(reference=[], worldtrainer=[])
    roles = [("hf", "reference"), ("world", "worldtrainer")]
    if drivingsdk is not None:
        roles.append(("drivingsdk", "drivingsdk"))
        runs["drivingsdk"] = []
    first = {}
    sdk_rows = {}
    baseline = None
    for slot in ("accuracy", "0", "1", "2"):
        steps = PUBLISH_STEPS if slot == "accuracy" else 60
        for role, label in roles:
            sdk = role == "drivingsdk"
            directory = drivingsdk if sdk else root
            env, rows = read_run(directory / slot / role, task, role, steps, seen)
            if baseline is None:
                baseline = env
            if env != baseline:
                raise ValueError(f"Changed controls in {slot}/{role}")
            reference = first.setdefault(steps, rows)
            repeat = sdk_rows.setdefault(steps, rows) if sdk else reference
            for a, b, previous, measured in zip(first[PUBLISH_STEPS][:steps], reference, repeat, rows, strict=True):
                if any(a[key] != measured[key] for key in WORK):
                    raise ValueError(f"Workload changed in {slot}/{role} at step {a['step']}")
                if sdk:
                    compare_work(b, measured)
                compare_step(previous, measured)
            if steps == 60:
                timed = rows[10:]
                runs[label].append([sum(r["seconds"] for r in timed), max(r["peak_bytes"] for r in timed)])
    result = dict(steps=PUBLISH_STEPS, runs=runs)
    if sdk_rows:
        result["sdk_accuracy"] = sdk_deltas(first[PUBLISH_STEPS], sdk_rows[PUBLISH_STEPS])
        result["sdk"] = dict(commit=SDK, runs=runs.pop("drivingsdk"), **sdk_deltas(first[60], sdk_rows[60]))
    return result


def publish(path, model, source, result):
    """Link SDK measurements only to the pair whose inputs and controls were checked."""
    html = path.read_text(encoding="utf-8")
    pair = dict(source=source, steps=result["steps"], runs=result["runs"])
    for key in ("measured", "driving"):
        match = re.search(rf"^const {key} = (.*?);$", html, re.MULTILINE | re.DOTALL)
        entries = json.loads(match.group(1))
        if key == "measured":
            entries.setdefault(model, {})["reference"] = pair
        elif "sdk" in result:
            entries[model] = dict(source=source, track="reference", baseline=pair["runs"], **result["sdk"])
        else:
            entries.pop(model, None)
        data = json.dumps(entries, ensure_ascii=False, allow_nan=False, indent=2).replace("<", r"\u003c")
        html = html[:match.start(1)] + data + html[match.end(1):]
    path.write_text(html, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=TASKS)
    parser.add_argument("root", type=Path)
    parser.add_argument("--drivingsdk", type=Path)
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--source")
    args = parser.parse_args()
    result = report(args.root, TASKS[args.model], args.drivingsdk)
    if args.panel:
        if not args.source:
            parser.error("--panel requires --source")
        publish(args.panel, args.model, args.source, result)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
