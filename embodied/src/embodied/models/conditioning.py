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

"""Host timing of frozen encoders used during WAM batch preparation."""

import time
from collections.abc import Iterator
from contextlib import contextmanager

import torch


def place_encoders(modules, resident, device):
    """Place selected frozen modules once. Only remaining modules move per microbatch."""
    if set(resident) - modules.keys() or any(p.requires_grad for m in modules.values() for p in m.parameters()):
        raise ValueError("Expected available frozen online encoders")
    for name, module in modules.items():
        if name in resident:
            module.to(device)
        else:
            module.cpu()
    return {name: module for name, module in modules.items() if name not in resident}


@contextmanager
def online_encoders(modules: dict[str, torch.nn.Module], device: torch.device) -> Iterator[dict[str, float]]:
    """Measure blocking host work without adding device synchronization to the training loop."""
    timings = {}
    try:
        for name, module in modules.items():
            start = time.perf_counter()
            module.to(device)
            timings[f"{name}_to_device_host_ms"] = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        yield timings
        timings["conditioning_host_ms"] = (time.perf_counter() - start) * 1000
    finally:
        for name, module in modules.items():
            start = time.perf_counter()
            module.cpu()
            timings[f"{name}_to_cpu_host_ms"] = (time.perf_counter() - start) * 1000
