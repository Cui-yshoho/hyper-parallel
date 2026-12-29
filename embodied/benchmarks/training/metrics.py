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

"""Measure synchronized training windows without depending on a device framework."""

import math
import statistics
import time
from collections.abc import Callable


def _integer(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def validate_plan(plan: dict) -> None:
    """Validate measurement parameters, independently of model and backend availability."""
    if not isinstance(plan, dict):
        raise ValueError("Expected a YAML mapping")
    for key in ("model", "dataset", "stage"):
        if not isinstance(plan.get(key), str) or not plan[key].strip():
            raise ValueError(f"Missing {key}")
    for key in ("hardware", "parallel", "batch", "measurement"):
        if not isinstance(plan.get(key), dict):
            raise ValueError(f"Missing {key} mapping")
    devices = _integer(plan["hardware"].get("devices"), "devices")
    replicas = _integer(plan["parallel"].get("data_parallel_size"), "data_parallel_size")
    if devices % replicas:
        raise ValueError("data_parallel_size must divide devices")
    batch = plan["batch"]
    for key in ("global", "micro", "accumulation"):
        _integer(batch.get(key), key)
    if batch["global"] != batch["micro"] * replicas * batch["accumulation"]:
        raise ValueError("global batch must equal micro * data_parallel_size * accumulation")
    window = plan["measurement"]
    if window.get("mode") not in ("preloaded", "end_to_end_online", "cached"):
        raise ValueError("Unsupported measurement mode")
    _integer(window.get("warmup"), "warmup", 0)
    for key in ("updates", "repeats"):
        _integer(window.get(key), key)
    names = plan.get("implementations")
    if not isinstance(names, list) or not names or not all(isinstance(n, str) and n.strip() for n in names):
        raise ValueError("Expected a nonempty list of implementation names")
    if len(set(names)) != len(names):
        raise ValueError("Duplicate implementation")


def validate_spatial_schedule(schedule: dict, steps: int) -> None:
    """Require ten held-out demonstrations with four unique positions per task."""
    def position(value):
        return type(value) is int and value >= 0

    if not isinstance(schedule, dict) or any(not isinstance(schedule.get(k), list)
                                             for k in ("indices", "windows", "held")):
        raise ValueError("Invalid Spatial schedule format")
    indices, windows, held = schedule["indices"], schedule["windows"], schedule["held"]
    if (len(indices) != steps or len(windows) != steps or len(held) != 40
            or not all(map(position, indices)) or len(set(indices)) != steps):
        raise ValueError("Invalid Spatial window schedule")
    episodes, counts, reserved = {}, {}, set()
    for row in held:
        if (not isinstance(row, dict) or not position(row.get("index")) or not position(row.get("episode"))
                or not isinstance(row.get("task"), str) or not row["task"].strip()):
            raise ValueError("Invalid Spatial holdout")
        task = row["task"]
        if episodes.setdefault(task, row["episode"]) != row["episode"]:
            raise ValueError("Invalid Spatial task split across demonstrations")
        counts[task] = counts.get(task, 0) + 1
        reserved.add(row["index"])
    excluded = set(episodes.values())
    if (len(episodes) != 10 or len(excluded) != 10 or set(counts.values()) != {4}
            or len(reserved) != 40 or not reserved.isdisjoint(indices)):
        raise ValueError("Invalid Spatial holdout coverage")
    seen = set()
    for window in windows:
        if (not isinstance(window, dict) or not position(window.get("episode"))
                or not position(window.get("frame")) or window["episode"] in excluded):
            raise ValueError("Invalid Spatial training window")
        seen.add((window["episode"], window["frame"]))
    if len(seen) != steps:
        raise ValueError("Invalid Spatial duplicate window")


def measure_rank(plan: dict, rank: int, update: Callable[[], int], synchronize: Callable[[], None],
                 barrier: Callable[[], None], reset_peak: Callable[[], None],
                 read_peak: Callable[[], tuple[int, int]]) -> dict:
    """Run one repeat from a fresh training state on each rank.

    Args:
        plan: Validated experiment configuration.
        rank: Global process index.
        update: Perform one complete optimizer update including accumulation.
            Return actual global sample count, identical across ranks. Include
            data loading in this callback for online measurements.
        synchronize: Wait for local device completion.
        barrier: Align all ranks before starting the timer.
        reset_peak: Reset device memory peaks after warmup.
        read_peak: Return allocated and reserved peak bytes.

    Returns:
        Local window record for aggregation after all ranks finish.
    """
    validate_plan(plan)
    if _integer(rank, "rank", 0) >= plan["hardware"]["devices"]:
        raise ValueError("rank out of range")
    window = plan["measurement"]
    for _ in range(window["warmup"]):
        update()
    synchronize()
    reset_peak()
    barrier()
    start = time.perf_counter()
    counts = [update() for _ in range(window["updates"])]
    synchronize()
    elapsed = time.perf_counter() - start
    allocated, reserved = read_peak()
    return dict(rank=rank, elapsed_s=elapsed, global_samples=counts,
                peak_allocated_bytes=allocated, peak_reserved_bytes=reserved)


def summarize_window(plan: dict, records: list[dict]) -> dict:
    """Compute global throughput from the slowest complete rank window."""
    validate_plan(plan)
    devices = plan["hardware"]["devices"]
    if not isinstance(records, list) or len(records) != devices or not all(isinstance(r, dict) for r in records):
        raise ValueError("Expected one record per device")
    if {_integer(r.get("rank"), "rank", 0) for r in records} != set(range(devices)):
        raise ValueError("Missing or duplicate rank")
    for record in records:
        elapsed = record.get("elapsed_s")
        if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError("Invalid elapsed_s")
        counts = record.get("global_samples")
        if not isinstance(counts, list) or len(counts) != plan["measurement"]["updates"]:
            raise ValueError("Incomplete measurement window")
        if any(_integer(n, "global_samples") != plan["batch"]["global"] for n in counts):
            raise ValueError("Actual sample count differs from fixed global batch")
        for key in ("peak_allocated_bytes", "peak_reserved_bytes"):
            _integer(record.get(key), key, 0)
    seconds = max(r["elapsed_s"] for r in records)
    samples = sum(records[0]["global_samples"])
    return dict(elapsed_s=seconds, samples=samples, samples_per_s=samples / seconds,
                samples_per_s_per_device=samples / seconds / devices,
                peak_allocated_bytes=max(r["peak_allocated_bytes"] for r in records),
                peak_reserved_bytes=max(r["peak_reserved_bytes"] for r in records))


def summarize_repeats(plan: dict, repeats: list[list[dict]]) -> dict:
    """Keep individual runs and report median and range without dropping failures."""
    validate_plan(plan)
    if not isinstance(repeats, list) or len(repeats) != plan["measurement"]["repeats"]:
        raise ValueError("Expected all configured repeats")
    runs = [summarize_window(plan, records) for records in repeats]
    stats = {}
    for key in runs[0]:
        values = [run[key] for run in runs]
        stats[key] = dict(median=statistics.median(values), minimum=min(values), maximum=max(values))
    return dict(runs=runs, statistics=stats)
