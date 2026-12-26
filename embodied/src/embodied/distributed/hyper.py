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

"""HyperParallel-only calls live in this adapter."""

from hyper_parallel import fully_shard, hsdp_sync_stream, init_device_mesh


def shard(model, device: str, size: int) -> None:
    """Wrap the root using HyperParallel."""
    frozen = {p for p in model.parameters() if not p.requires_grad}
    mesh = init_device_mesh(device, (size,))
    for unit in getattr(model, "fsdp_units", tuple)():
        fully_shard(unit, mesh=mesh, ignored_params=frozen.intersection(unit.parameters()), reshard_after_forward=False)
    fully_shard(model, mesh=mesh, ignored_params=frozen, reshard_after_forward=False)


def finish_backward() -> None:
    """Ensure outstanding gradient reductions are complete before clipping."""
    hsdp_sync_stream()
