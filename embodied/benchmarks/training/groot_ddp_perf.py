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

"""Time matched GR00T DDP launches without per-tensor diagnostic reads or export."""

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

from .groot import ROLES, read, write
from .groot_ddp import MatchedWindows, train
from .metrics import summarize_repeats
from .native_trace import _seed


PLAN = {
    "model": "groot_n17", "stage": "sft", "dataset": "libero_spatial", "seed": 42,
    "hardware": {"device": "npu", "devices": 8},
    "parallel": {"strategy": "ddp", "data_parallel_size": 8},
    "batch": {"global": 16, "micro": 1, "accumulation": 2},
    "measurement": {"mode": "end_to_end_online", "warmup": 10, "updates": 50, "repeats": 3},
    "implementations": list(ROLES),
}


class TimedWindows(MatchedWindows):
    """Keep matched preprocessing, RNG and weighting. Time whole optimizer updates."""

    save_policy = False

    def attach(self, model):
        self.times = []
        self.norms = []
        original = model.forward

        def forward(batch, *args, **kwargs):
            _seed(142000 + self.micro * 8 + self.rank)
            loss, pieces = original(batch, *args, **kwargs)
            start = self.micro // 2 * 16
            if self.output.name == "lerobot":
                count = self.samples[self.micro]["count"]
                loss = loss * (16 * count / sum(self.counts[start:start + 16]))
            self.micro += 1
            return loss, pieces

        model.forward = forward

    def record(self, norm):
        if self.micro % 2 or self.micro != len(self.samples) or self.micro != 2 * (len(self.norms) + 1):
            raise ValueError("Incomplete optimizer update")
        self.norms.append(float(norm))
        step = len(self.norms)
        warmup = PLAN["measurement"]["warmup"]
        if step == warmup:
            torch.npu.synchronize()
            torch.npu.reset_peak_memory_stats()
            dist.barrier()
            torch.npu.synchronize()
            self.start = time.perf_counter()
        elif step > warmup:
            if step == self.steps:
                torch.npu.synchronize()
            self.times.append(time.perf_counter() - self.start)
        if step == self.steps:
            record = dict(rank=self.rank, elapsed_s=self.times[-1],
                          peak_allocated_bytes=torch.npu.max_memory_allocated(),
                          peak_reserved_bytes=torch.npu.max_memory_reserved(),
                          elapsed_by_step_s=self.times, samples=self.samples, grad_norms=self.norms,
                          torch_version=str(torch.__version__))
            print(json.dumps(record, allow_nan=False), file=self.stream, flush=True)


def check_rank(record, rank, windows):
    """Map each local microbatch back to its prescribed global sample position."""
    timing = PLAN["measurement"]
    warmup, updates = timing["warmup"], timing["updates"]
    steps = warmup + updates
    samples, norms, times = record["samples"], record["grad_norms"], record["elapsed_by_step_s"]
    if record["rank"] != rank or len(samples) != steps * 2 or len(norms) != steps:
        raise ValueError("Missing DDP rank or incomplete training")
    if not all(type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in norms):
        raise ValueError("Invalid gradient norm")
    if not 0 < record["peak_allocated_bytes"] <= record["peak_reserved_bytes"]:
        raise ValueError("Missing or inconsistent NPU memory peaks")
    if (len(times) != updates or times[-1] != record["elapsed_s"]
            or not all(math.isfinite(t) and t > prev for t, prev in zip(times, [0.] + times[:-1]))):
        raise ValueError("Invalid timed window")
    for micro, row in enumerate(samples):
        position = micro * 8 + rank
        if tuple(row[k] for k in ("index", "episode", "frame", "count")) != windows[position]:
            raise ValueError(f"Unexpected DDP sample at global position {position}")
    return (len(samples) - 2 * warmup) // updates


def summarize(root):
    """Accept only complete independent launches with the same initial weights and work."""
    from .groot import expected_windows, spatial_metadata

    cfg = PLAN["measurement"]
    steps = cfg["warmup"] + cfg["updates"]
    held, windows = expected_windows(spatial_metadata(), steps * 16, PLAN["seed"])
    initial = version = None
    results = {}
    for role in ROLES:
        repeats = []
        for repeat in range(1, cfg["repeats"] + 1):
            folder = root / f"run{repeat}" / role
            plan = read(folder / "plan.json")
            if initial is None:
                initial = plan["initial"]
            if (not initial or initial != plan["initial"] or plan["held"] != held
                    or read(folder / "done.json")["steps"] != steps or plan["steps"] != steps):
                raise ValueError(f"Different DDP plan or incomplete run in {folder}")
            records = [read(folder / f"rank{rank}.jsonl") for rank in range(8)]
            count = sum(check_rank(r, rank, windows) for rank, r in enumerate(records))
            for r in records:
                if version is None:
                    version = r["torch_version"]
                if not version or r["torch_version"] != version:
                    raise ValueError("Different Torch versions")
                r["global_samples"] = [count] * cfg["updates"]
            repeats.append(records)
        results[role] = summarize_repeats(PLAN, repeats)
    return dict(plan=PLAN, torch_version=version, results=results, accuracy="not_run")


def run_all(root):
    """Alternate the two implementations on the same devices, one fresh launch per repeat."""
    root.mkdir(parents=True)
    for repeat in range(1, PLAN["measurement"]["repeats"] + 1):
        for role in ROLES if repeat % 2 else reversed(ROLES):
            print(f"Repeat {repeat}: {role}", flush=True)
            subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone",
                            "--nproc-per-node=8", "-m", "benchmarks.training.groot_ddp_perf",
                            role, "--root", str(root / f"run{repeat}")], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["run", *ROLES, "summarize"])
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    if args.role == "run":
        run_all(args.root)
    if args.role in ("run", "summarize"):
        report = summarize(args.root)
        write(args.root / "performance.json", report)
        for role, result in report["results"].items():
            print(role, result["statistics"]["samples_per_s"])
        return
    cfg = PLAN["measurement"]
    train(args.root.resolve(), args.role, cfg["warmup"] + cfg["updates"], TimedWindows)


if __name__ == "__main__":
    main()
