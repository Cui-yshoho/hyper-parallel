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

"""GR00T N1.7: independent update check, paired training, held-out and LIBERO evaluation."""

import argparse
import hashlib
import json
import math
import os
from bisect import bisect_right
import subprocess
import sys
from pathlib import Path
from statistics import fmean

ROLES = ("lerobot", "worldtrainer")
SPATIAL_STEPS = 280


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    data = json.dumps(obj, indent=2, allow_nan=False)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(data + "\n")


def export_digest(path):
    """Bind simulation results to the trained weights and processor assets."""
    files = sorted(p for p in path.rglob("*") if p.is_file())
    if not (path / "config.json").is_file() or not any(p.suffix == ".safetensors" for p in files):
        raise ValueError(f"Incomplete policy export: {path}")
    digest = hashlib.sha256()
    for file in files:
        digest.update(json.dumps([str(file.relative_to(path)), file.stat().st_size]).encode())
        with file.open("rb") as stream:
            for chunk in iter(lambda: stream.read(4 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()


def spatial_metadata():
    """Read the source descriptors independently of either training iterator."""
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata

    root = Path(os.environ["ASSET_ROOT"]) / "data/LIBERO_LeRobot_v3/libero_spatial"
    return LeRobotDatasetMetadata("nvidia/LIBERO_LeRobot_v3", root=root)


def expected_windows(meta, steps, seed):
    """Replay the benchmark contract from episode spans, without using the workers' schedule."""
    import torch

    spans = []
    last = {}
    seen = set()
    cursor = 0
    for row in meta.episodes:
        episode = int(row["episode_index"])
        start, end = int(row["dataset_from_index"]), int(row["dataset_to_index"])
        if episode in seen or start != cursor or end <= start or len(row["tasks"]) != 1:
            raise ValueError("Invalid Spatial episode metadata")
        task = row["tasks"][0]
        last[task] = episode
        seen.add(episode)
        spans.append((episode, task, start, end))
        cursor = end
    if cursor != meta.total_frames:
        raise ValueError("Spatial frame count disagrees with episode metadata")

    held, training, ends = [], [], []
    size = 0
    for episode, task, start, end in spans:
        length = end - start
        if episode == last[task]:
            if length < 4:
                raise ValueError("Short holdout episode")
            held.extend([start + i * length // 4, episode] for i in range(4))
        else:
            training.append((episode, length, start))
            size += length
            ends.append(size)
    if not training or not held:
        raise ValueError("Empty Spatial split")
    expected = []
    for epoch in range((steps + size - 1) // size):
        generator = torch.Generator().manual_seed(seed + epoch)
        order = torch.randperm(size, generator=generator)
        for pos in order[:steps - len(expected)].tolist():
            slot = bisect_right(ends, pos)
            episode, length, start = training[slot]
            remaining = ends[slot] - pos
            frame = length - remaining
            expected.append((start + frame, episode, frame, 7 * min(40, remaining)))
        del order
    return held, expected


def training_summary(runs, steps, seed=42):
    """Compare actual training windows, not just the requested sample order."""
    left, right = runs
    if left["held"] != right["held"] or not left["held"]:
        raise ValueError("Different or missing validation windows")
    planned_held, planned = expected_windows(spatial_metadata(), steps, seed)
    if left["held"] != planned_held:
        raise ValueError("Validation split differs from the Spatial plan")
    held = {episode for _, episode in left["held"]}
    if not left["assets"] or left["assets"] != right["assets"]:
        raise ValueError("Different training assets")
    if len({r["policy"] for r in runs}) != 2:
        raise ValueError("Both runs point to the same export")
    summary = {}
    for role, run in zip(ROLES, runs):
        rows = run["rows"]
        if run["role"] != role or len(rows) != steps:
            raise ValueError(f"{role}: missing updates or wrong role")
        for step, row in enumerate(rows, 1):
            if (row["episode"], row["frame"], row["count"]) != planned[step - 1][1:]:
                raise ValueError(f"{role}: unexpected training window or supervision at step {step}")
            if (row["step"] != step or row["episode"] in held or row["count"] <= 0
                    or not math.isfinite(row["loss"])):
                raise ValueError(f"{role}: invalid training evidence at step {step}")
        n = max(1, steps // 4)
        summary[role] = dict(first_mean=fmean(r["loss"] for r in rows[:n]),
                             last_mean=fmean(r["loss"] for r in rows[-n:]))
    return summary


def validation_summary(results, held, draws):
    """Weight by valid action coordinates. Reject different model inputs or missing draws."""
    expected = [(index, episode, draw) for index, episode in held for draw in range(draws)]
    summary = {}
    for role, rows in zip(ROLES, results):
        if [(r["index"], r["episode"], r["draw"]) for r in rows] != expected or not rows:
            raise ValueError(f"{role}: incomplete validation")
        if any(type(r["count"]) is not int or not 0 < r["count"] <= 280 or r["count"] % 7
               or r["seed"] != 100000 + r["index"] * draws + r["draw"]
               or not r["inputs"] or not r["target"]
               or any(type(r[k]) not in (float, int) or not math.isfinite(r[k]) or r[k] < 0
                      for k in ("loss", "action_mae", "arm_mae"))
               or type(r["gripper_correct"]) is not bool for r in rows):
            raise ValueError("Invalid held-out observations")
        summary[role] = {"loss": sum(r["loss"] * r["count"] for r in rows) / sum(r["count"] for r in rows),
                         "first_action_mae": fmean(r["action_mae"] for r in rows),
                         "first_arm_mae": fmean(r["arm_mae"] for r in rows),
                         "gripper_accuracy": fmean(r["gripper_correct"] for r in rows)}
    for a, b in zip(*results):
        for field in ("inputs", "count", "seed", "target"):
            if a[field] != b[field]:
                raise ValueError(f"Validation {field} differs at window {a['index']}")
    summary["worldtrainer_minus_lerobot"] = {
        key: summary["worldtrainer"][key] - summary["lerobot"][key] for key in summary["lerobot"]
    }
    return summary


def paired_libero(results, tasks, episodes, seed, n_action_steps=40):
    """Compute paired outcomes only for matching tasks, budgets and initial observations."""
    summary = []
    expected = {(task, i) for task in tasks for i in range(episodes)}
    sides = []
    for result in results:
        horizon = result.get("n_action_steps")
        if type(horizon) is not int or horizon != n_action_steps or not 1 <= horizon <= 40:
            raise ValueError("Unexpected GR00T execution horizon")
        settings = result["settings"]
        if settings != dict(suite="libero_spatial", episodes_per_task=episodes, seed=seed, settle_steps=10):
            raise ValueError("Unexpected LIBERO settings")
        records = {}
        if {t["task_id"] for t in result["per_task"]} != set(tasks) or len(result["per_task"]) != len(tasks):
            raise ValueError("Incomplete LIBERO task coverage")
        for task in result["per_task"]:
            if task["task_group"] != "libero_spatial":
                raise ValueError("Wrong LIBERO suite")
            if task["max_steps"] != SPATIAL_STEPS:
                raise ValueError("Unexpected LIBERO Spatial step budget")
            starts = set()
            for row in task["metrics"]["per_episode"]:
                i = row["episode_ix"]
                key = task["task_id"], i
                if (key in records or row["seed"] != seed + i or type(row["success"]) is not bool
                        or not 1 <= row["steps"] <= task["max_steps"] or not row["initial"]):
                    raise ValueError(f"Invalid LIBERO evidence: {key}")
                if row["initial"] in starts:
                    raise ValueError(f"Repeated initial observation within task: {key}")
                starts.add(row["initial"])
                records[key] = (task["task_group"], task["max_steps"], row["initial"], row["success"])
        if records.keys() != expected:
            raise ValueError("Incomplete LIBERO episode coverage")
        sides.append(records)
    a, b = sides
    for key in sorted(expected):
        if a[key][:3] != b[key][:3]:
            raise ValueError(f"Different task, budget or initial observation: {key}")
    for task in [*tasks, None]:
        pairs = [(a[k][3], b[k][3]) for k in expected if task is None or k[0] == task]
        ref, candidate = (sum(side) for side in zip(*pairs))
        summary.append(dict(task_id=task, episodes=len(pairs), lerobot_successes=ref,
                            worldtrainer_successes=candidate, lerobot_pct=100 * ref / len(pairs),
                            worldtrainer_pct=100 * candidate / len(pairs),
                            delta_pp=100 * (candidate - ref) / len(pairs),
                            only_lerobot=pairs.count((True, False)), only_worldtrainer=pairs.count((False, True))))
    return dict(per_task=summary[:-1], overall=summary[-1], n_action_steps=n_action_steps,
                max_steps=SPATIAL_STEPS)


def worker(python, phase, role, root, output):
    destination = output / role
    destination.mkdir()
    print(phase, role, destination, flush=True)
    subprocess.run([python, "-m", "benchmarks.training.groot_worker", phase, role,
                    str(root), str(destination)], check=True)
    return read(destination / "result.json")


def backend_check(root, plan, timeout, reuse):
    """Keep two-device WorldTrainer evidence separate from the external comparison."""
    if not plan["check_backends"]:
        return "not_run"
    folder = root / "backends"
    if not reuse:
        subprocess.run([sys.executable, "-m", "benchmarks.training.suite", "--track", "backends",
                        "--phase", "continuity", "--models", "groot", "--device", plan["device"],
                        "--steps", "128", "--split", "96", "--accumulation", "2",
                        "--timeout", str(timeout), "--output", str(folder)], check=True)
    result = read(folder / "groot/continuity/continuity.json")
    if (result["status"] != "matched" or not result["reduction_verified"]
            or not all(result["backends"][k]["replay_verified"] for k in ("torch", "hyper"))):
        raise ValueError("Incomplete two-device reduction or replay check")
    return "matched"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--training-run", type=Path, help="Evaluate a completed paired run in a fresh directory")
    parser.add_argument("--check-backends", action="store_true", help="Also run two-device reduction and replay")
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--device", choices=("npu", "cuda"), default="npu")
    parser.add_argument("--reference-python", default=sys.executable)
    parser.add_argument("--check-steps", type=int, default=100)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--timeout", type=int, default=14400, help="Seconds per diagnostic worker")
    parser.add_argument("--task-ids", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--n-action-steps", type=int, default=40,
                        help="GR00T actions per observation on both sides (1 to 40)")
    parser.add_argument("--draws", type=int, default=2)
    args = parser.parse_args()
    if (not 1 <= args.n_action_steps <= 40 or min(args.steps, args.check_steps) < 2
            or min(args.draws, args.episodes, args.timeout) < 1
            or len(set(args.task_ids)) != len(args.task_ids) or not set(args.task_ids) <= set(range(10))
            or ((args.train_only or args.check_backends) and args.training_run)):
        parser.error("Use 1..40 actions, >=2 training/check steps, positive counts and unique Spatial tasks 0..9")
    out = args.output.resolve()
    out.mkdir(parents=True)
    root = args.training_run.resolve() if args.training_run else out
    if not args.training_run:
        write(root / "plan.json", dict(steps=args.steps, device=args.device, seed=42,
                                       check_steps=args.check_steps, check_backends=args.check_backends))
        subprocess.run([sys.executable, "-m", "benchmarks.training.suite", "--models", "groot",
                        "--track", "native", "--phase", "accuracy", "--device", args.device,
                        "--steps", str(args.check_steps), "--timeout", str(args.timeout),
                        "--reference-python", args.reference_python, "--output", str(root / "diagnostic")],
                       check=True)
    plan = read(root / "plan.json")
    check = read(root / "diagnostic/groot/accuracy/accuracy.json")
    if (check["status"] != "sampled_match" or check["scope"] != "independent_pipeline"
            or check["backends"] != ["lerobot", "torch"] or check["model"] != "groot_n17"
            or check["steps"] != plan["check_steps"] or check["differences"]
            or [r["step"] for r in check["observations"]] != list(range(1, check["steps"] + 1))):
        raise ValueError("Incomplete independent GR00T numerical comparison")
    backend = backend_check(root, plan, args.timeout, args.training_run is not None)
    if not args.training_run:
        for role, python in zip(ROLES, (args.reference_python, sys.executable)):
            worker(python, "train", role, root, root)
    runs = [read(root / role / "result.json") for role in ROLES]
    summary = dict(training_run=str(root), plan=plan, numerical_check=check["status"], backend_replay=backend,
                   training=training_summary(runs, plan["steps"], plan["seed"]), quality_verified=False,
                   exports={run["role"]: run["digest"] for run in runs})
    if not args.training_run:
        write(root / "training.json", summary)
    else:
        saved = read(root / "training.json")
        if saved != {**summary, "training_run": saved["training_run"]}:
            raise ValueError("Training summary differs from source evidence")
    if args.train_only:
        return
    evaluation = out / "evaluation"
    evaluation.mkdir()
    write(evaluation / "protocol.json", dict(tasks=args.task_ids, episodes=args.episodes, draws=args.draws,
                                               n_action_steps=args.n_action_steps, max_steps=SPATIAL_STEPS))
    for phase in ("validation", "libero"):
        folder = evaluation / phase
        folder.mkdir()
        results = [worker(sys.executable, phase, role, root, folder) for role in ROLES]
        if phase == "validation":
            summary[phase] = validation_summary(results, runs[0]["held"], args.draws)
            write(evaluation / "validation.json", summary[phase])
        else:
            summary[phase] = paired_libero(results, args.task_ids, args.episodes, plan["seed"],
                                           args.n_action_steps)
    write(out / "comparison.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
