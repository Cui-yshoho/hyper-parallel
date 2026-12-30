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



"""Run the regular training CLI with diagnostic NPU timings, outside benchmark runs."""

import json
from contextlib import ExitStack
from functools import wraps
from unittest.mock import patch

import torch

from embodied import train


def _event():
    event = torch.npu.Event(enable_timing=True)
    event.record()
    return event


def _timed(fn, stage, events):
    @wraps(fn)
    def call(*args, **kwargs):
        with torch.autograd.profiler.record_function("WT_" + stage):
            start = _event()
            result = fn(*args, **kwargs)
            events.append((stage, start, _event()))
            return result

    return call


class ProfiledTrainer(train.WorldTrainer):
    """Collect default-stream intervals per rank, plus one rank-zero CPU and NPU trace."""

    def update(self):
        # Keep the optional Ascend profiler out of CPU-only imports.
        from torch_npu import profiler

        if self.backend.device.type != "npu":
            raise ValueError("NPU profiling requires --device npu")
        rank = self.backend.rank
        traced = rank == 0 and self.step == 8
        events = []
        with ExitStack() as stack:
            if traced:
                stack.enter_context(profiler.profile(
                    activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
                    on_trace_ready=profiler.tensorboard_trace_handler(str(self.output / "trace")),
                ))
            for obj, name in ((self.windows, "fetch"), (self.forward_model, "forward"),
                              (self.backend, "backward"), (self.backend, "clip"), (self.optimizer, "step")):
                label = "optimizer" if name == "step" else name
                stack.enter_context(patch.object(obj, name, _timed(getattr(obj, name), label, events)))
            metrics = super().update()
        row = dict(step=self.step, profiled=traced, ms=metrics["step_time_ms"], loss=metrics["loss"],
                   peak_mib=torch.npu.max_memory_allocated() / 2**20)
        for name, start, end in events:
            row[name] = row.get(name, 0.) + start.elapsed_time(end)
        with (self.output / f"events-{rank}.jsonl").open("a", encoding="utf-8") as log:
            print(json.dumps(row, allow_nan=False), file=log)
        return metrics


if __name__ == "__main__":
    with patch.object(train, "WorldTrainer", ProfiledTrainer):
        train.main()
