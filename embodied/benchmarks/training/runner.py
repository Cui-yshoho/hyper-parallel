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

"""Run one local SFT benchmark plan. Invoke from the embodied directory.

After installing the training package, run a CPU check:
  python -m benchmarks.training.runner benchmarks/training/configs/smoke.yaml --output outputs/smoke-bench

Set ASSET_ROOT as described in QUICKSTART.md. Use a fresh output for each plan:
  python -m benchmarks.training.runner benchmarks/training/configs/groot.yaml --output outputs/dual
  python -m benchmarks.training.runner benchmarks/training/configs/groot_single.yaml --output outputs/reference \
      --lerobot-python /path/to/lerobot-env/bin/python

The dual plan launches torchrun itself. The reference plan expects LeRobot b07adcc5
with GR00T and Accelerate, PyYAML and locally available backbone processor assets.
Its native sampler, optimizer schedule and preprocessing can differ from WorldTrainer.
Only online windows are measured. CPU memory zeros mean no accelerator. Inspect
comparison.json and each repeat's native config, command, logs and rank records.
No training-quality verdict or cross-framework speedup is inferred.
"""

import argparse
import hashlib
import json
import math
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

import yaml

from .metrics import summarize_window, validate_plan
from .report import archive, validate_execution


REFERENCES = {"groot_n17": "lerobot_step", "pi05": "lerobot_step",
              "openwam_alpha": "openwam_step", "cosmos3_edge": "openwam_step", "fastwam": "fastwam_step"}


def support(plan: dict, name: str) -> None:
    """Fail closed on unsupported experiments instead of substituting defaults."""
    models = {"smoke": "synthetic", "groot_n17": "libero_spatial", "pi05": "libero_spatial",
              "fastwam": "libero_spatial", "openwam_alpha": "openwam_libero", "cosmos3_edge": "openwam_libero"}
    if plan["stage"] != "sft" or models.get(plan["model"]) != plan["dataset"]:
        raise ValueError("Unsupported model, dataset or stage")
    fields = {"hardware": {"device", "devices"}, "batch": {"global", "micro", "accumulation"},
              "parallel": {"strategy", "data_parallel_size"}, "measurement": {"mode", "warmup", "updates", "repeats"}}
    if set(plan) != set(fields) | {"model", "stage", "seed", "dataset", "implementations"}:
        raise ValueError("Expected packaged recipe settings only. Unsupported or missing plan options")
    for key, keys in fields.items():
        if set(plan[key]) != keys:
            raise ValueError(f"Unsupported or missing {key} options")
    if type(plan["seed"]) is not int or not 0 <= plan["seed"] < 2**32:
        raise ValueError("Invalid seed")
    count = plan["hardware"]["devices"]
    device = plan["hardware"]["device"]
    if device not in ("cpu", "cuda", "npu") or (device == "cpu" and count > 1):
        raise ValueError("Unsupported device layout")
    if plan["measurement"]["mode"] != "end_to_end_online" or count != plan["parallel"]["data_parallel_size"]:
        raise ValueError("Only online data-parallel windows are supported")
    expected = "single" if count == 1 else "fsdp2"
    if plan["parallel"]["strategy"] != expected:
        raise ValueError(f"Expected {expected} for {count} devices")
    if name in REFERENCES.values():
        if (REFERENCES.get(plan["model"]) != name or count != 1 or plan["batch"]["accumulation"] != 1
                or plan["implementations"] != [name, "torch"]):
            raise ValueError("Expected the matching upstream step and single-device WorldTrainer")
    elif name in ("lerobot", "openwam", "fastwam"):
        if (count != 1 or REFERENCES.get(plan["model"]) != name + "_step"
                or plan["batch"]["accumulation"] != 1):
            raise ValueError("Expected the matching native trainer on one device with accumulation=1")
        if name == "fastwam" and device not in ("cuda", "npu"):
            raise ValueError("Native FastWAM requires CUDA or NPU.")
    elif name not in ("torch", "hyper") or (name == "hyper" and count == 1):
        raise ValueError("Expected torch, multi-device hyper or single-device lerobot")


def _launch(command, directory, timeout, progress=None):
    with (directory / "run.log").open("x", encoding="utf-8") as log:
        env = os.environ.copy()
        if "lerobot" in command:
            env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env)
        try:
            if progress is None:
                proc.wait(timeout=timeout)
            else:
                deadline = time.monotonic() + timeout
                while proc.poll() is None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(command, timeout)
                    try:
                        proc.wait(timeout=min(1, remaining))
                    except subprocess.TimeoutExpired:
                        progress()
                progress()  # Include the final flushed record.
            if proc.returncode:
                raise RuntimeError(f"Worker failed, see {log.name}")
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


def launch_worker(python: str, name: str, root: Path, directory: Path, count: int,
                  timeout: int, diagnostic: bool = False, *, progress=None, trajectory=False, spatial=False) -> str:
    """Run the selected backend once in a clean process or torchrun group."""
    command = [python]
    if name == "fastwam" and json.loads((root / "plan.json").read_text())["hardware"]["device"] == "cuda":
        checkout = Path(os.environ["FASTWAM_ROOT"]).resolve()
        source = checkout / "scripts/accelerate_configs/accelerate_zero1_ds.yaml"
        config = yaml.safe_load(source.read_text(encoding="utf-8"))
        ds = config["deepspeed_config"]
        ds["deepspeed_config_file"] = str(checkout / ds["deepspeed_config_file"])
        local = directory / "accelerate.yaml"
        local.write_text(yaml.safe_dump(config), encoding="utf-8")
        command.extend(["-m", "accelerate.commands.launch", "--config_file", str(local), "--num_processes", "1"])
    elif count > 1 or name == "openwam":
        command.extend(["-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={count}"])
    command.extend(["-m", "benchmarks.training.worker", str(root / "plan.json"), name, str(directory)])
    if diagnostic:
        command.append("--trajectory" if trajectory else "--diagnostic")
    elif spatial:
        command.append("--spatial")
    line = shlex.join(command)
    (directory / "command.txt").write_text(line, encoding="utf-8")
    _launch(command, directory, timeout, progress)
    return line


def _run(plan, source, name, root, python, timeout, *, spatial=False):
    commands = []
    count = plan["hardware"]["devices"]
    for index in range(plan["measurement"]["repeats"]):
        directory = root / name / str(index)
        directory.mkdir(parents=True)
        commands.append(launch_worker(python, name, root, directory, count, timeout, spatial=spatial))
    return _archive_runs(plan, source, name, root, commands)


def _archive_runs(plan, source, name, root, commands):
    """Validate and archive fresh process records, including separately launched repeats."""
    if len(commands) != plan["measurement"]["repeats"]:
        raise ValueError("Incomplete benchmark launches")
    repeats = []
    evidence = None
    for index in range(len(commands)):
        directory = root / name / str(index)
        records = []
        for rank in range(plan["hardware"]["devices"]):
            data = json.loads((directory / f"rank-{rank}.json").read_text(encoding="utf-8"))
            record = data.pop("record")
            proof = record["optimizer"]
            if (proof["start"] != plan["measurement"]["warmup"]
                    or proof["end"] - proof["start"] != plan["measurement"]["updates"]
                    or min(proof["groups"], proof["active"]) < 1
                    or len(record["work"]) != plan["measurement"]["updates"]):
                raise ValueError("Invalid measured optimizer or workload evidence")
            records.append(record)
            validate_execution(plan, name, data)
            if evidence is not None and evidence != data:
                raise ValueError("Runtime metadata changed across ranks or repeats")
            evidence = data
        if not any(record["optimizer"]["changed"] for record in records):
            raise ValueError("No optimizer weight change in measured window")
        for rows in zip(*(record["work"] for record in records), strict=True):
            if (not rows[0] or any(row.keys() != rows[0].keys() for row in rows)
                    or any(sum(row[k] for row in rows) <= 0 for k in rows[0])):
                raise ValueError("Missing global supervision in measured update")
        summarize_window(plan, records)
        repeats.append(records)
    payload = dict(**evidence, plan=plan, implementation=name, command="\n".join(commands), repeats=repeats)
    result = archive(source, json.dumps(payload, allow_nan=False), root / name / "archive")
    return dict(status="measured", quality_verified=False, statistics=result["statistics"],
                effective_config=evidence["effective_config"], inventory=evidence.get("inventory"))


def _check_spatial_losses(plan, root):
    """Compare warmup and measured losses outside the timer, including all fresh repeats."""
    expected = None
    steps = plan["measurement"]["warmup"] + plan["measurement"]["updates"]
    for name in plan["implementations"]:
        for index in range(plan["measurement"]["repeats"]):
            path = root / name / str(index) / "metrics.jsonl"
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            if len(rows) != steps:
                raise ValueError(f"Incomplete Spatial losses for {name} repeat {index}")
            for step, row in enumerate(rows, 1):
                if (row["step"] != step or not math.isfinite(row["loss"])
                        or (expected is not None and row["loss"] != expected[step - 1]["loss"])):
                    raise ValueError(f"Spatial loss mismatch on {name} repeat {index} step {step}")
            expected = rows


def _check_work(plan, root, results):
    """Do not publish native pairs that timed different effective training work."""
    names = plan["implementations"]
    if (names[0] not in ("lerobot", "openwam", "fastwam") or plan["model"] == "groot_n17"
            or plan["hardware"]["device"] != "npu" or len(names) != 2
            or any(results[name]["status"] != "measured" for name in names)):
        return
    work, schedules = [], []
    for name in names:
        archive_path = root / name / "archive/records.json"
        archive_data = json.loads(archive_path.read_text(encoding="utf-8"))
        records = archive_data["repeats"]
        work.extend(repeat[0]["work"] for repeat in records)
        field = "spatial_schedule_sha256"
        schedules.extend((archive_data.get("effective_config", {}).get(field),
                          results[name].get("effective_config", {}).get(field)))
        for index in range(len(records)):
            path = root / name / str(index) / "schedule.json"
            schedules.append(hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None)
    if len(set(schedules)) != 1:
        for name in names:
            results[name] = dict(status="inconclusive", reason="Spatial schedules differ or evidence is missing")
    elif not work or any(window != work[0] for window in work):
        for name in names:
            results[name] = dict(status="inconclusive", reason="Measured supervision differs across runs")
    elif schedules[0] is not None:
        try:
            _check_spatial_losses(plan, root)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            for name in names:
                results[name] = dict(status="inconclusive", reason=str(exc))


def main() -> None:
    """Launch independent repeats and keep failures visible in the comparison."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-python", "--lerobot-python", default=sys.executable)
    parser.add_argument("--timeout", type=int, default=3600, help="Seconds per repeat")
    parser.add_argument("--spatial", action="store_true", help="Time the seeded Spatial trajectory without probes")
    args = parser.parse_args()
    source = args.plan.read_text(encoding="utf-8")
    plan = yaml.safe_load(source)
    validate_plan(plan)
    if args.spatial and (plan["implementations"] != [REFERENCES.get(plan["model"], "").removesuffix("_step"), "torch"]
                         or plan["model"] not in ("pi05", "fastwam", "openwam_alpha", "cosmos3_edge")
                         or plan["hardware"]["device"] != "npu" or plan["batch"]["global"] != 1):
        parser.error("--spatial requires a native LIBERO single-NPU plan with batch 1")
    if args.timeout <= 0 or any(k in os.environ for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK")):
        parser.error("Launch once outside torchrun with a positive timeout")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / "plan.json").write_text(json.dumps(plan, allow_nan=False), encoding="utf-8")
    results = {}
    for name in plan["implementations"]:
        try:
            support(plan, name)
        except ValueError as exc:
            results[name] = dict(status="unsupported", reason=str(exc))
            continue
        python = args.reference_python if name in ("lerobot", "fastwam", "openwam") else sys.executable
        try:
            results[name] = _run(plan, source, name, root, python, args.timeout, spatial=args.spatial)
        except subprocess.TimeoutExpired as exc:
            results[name] = dict(status="timeout", reason=str(exc))
        except (RuntimeError, OSError, ValueError, KeyError, TypeError) as exc:
            results[name] = dict(status="failed", reason=str(exc))
    _check_work(plan, root, results)
    report = json.dumps(results, indent=2, allow_nan=False)
    (root / "comparison.json").write_text(report + "\n", encoding="utf-8")
    print(report)
    if any(item["status"] != "measured" for item in results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
