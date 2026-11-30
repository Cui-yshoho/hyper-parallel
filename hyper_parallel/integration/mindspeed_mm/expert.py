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
"""Preserve native expert dispatch with Hyper-owned EP/FSDP storage metadata."""

from importlib import import_module
from typing import Any

import torch
from torch.distributed.fsdp import CPUOffloadPolicy
from torch.distributed.tensor import DTensor as TorchDTensor, Shard

from hyper_parallel import DTensor
from hyper_parallel.core.fully_shard.utils import SourceShardMetaInfo
from hyper_parallel.integration.torch import fully_shard
from hyper_parallel.integration.torch.dtensor import to_hyper_mesh, to_hyper_placement


def build_expert_bindings(optimizer: Any) -> list:
    """Retain host expert partitioning, forward dispatch and optimizer grouping."""
    partition = import_module("mindspeed_mm.fsdp.distributed.expert_parallel.expert_parallel")
    wrapping = import_module("mindspeed_mm.fsdp.distributed.expert_parallel.expert_fully_shard_parallel")
    parallelize = import_module("mindspeed_mm.fsdp.distributed.torch_parallelize")
    state = import_module("mindspeed_mm.fsdp.distributed.parallel_state")
    native_partition = partition.distribute_experts_module
    source_layouts = {}
    hyper_root = None

    def distribute_experts_module(module: torch.nn.Module, mesh: Any) -> Any:
        nonlocal hyper_root
        if hyper_root is None:
            hyper_root = to_hyper_mesh(state.get_parallel_state().ep_fsdp_device_mesh)
        native_partition(module, mesh)
        # A plain EP-local compute parameter lets the native expert forward use
        # its existing local matmul path. Hyper keeps the full source layout for
        # FSDP storage, reductions, HF loading and checkpoint transport.
        for leaf in module.modules():
            for name, parameter in tuple(leaf.named_parameters(recurse=False)):
                if not isinstance(parameter, TorchDTensor):
                    raise TypeError("Native EP partitioning must provide layout-aware expert parameters.")
                local = torch.nn.Parameter(parameter.to_local(), requires_grad=parameter.requires_grad)
                source_layouts[local] = SourceShardMetaInfo(
                    hyper_root[tuple(parameter.device_mesh.mesh_dim_names)],
                    tuple(to_hyper_placement(placement) for placement in parameter.placements),
                )
                leaf.register_parameter(name, local)
        return module

    def expert_fully_shard_modules(model: torch.nn.Module, mesh: Any, ep_plan: Any, fsdp_plan: Any) -> Any:
        mesh = to_hyper_mesh(hyper_root)[tuple(mesh.mesh_dim_names)]
        # Torch's explicit divisor covers the complete reduction; its HSDP
        # all-reduce is SUM in this mode, not another replica average.
        divisor = ep_plan._gradient_divide_factor  # pylint: disable=protected-access
        factor = to_hyper_mesh(mesh).size() / divisor
        hook_modules = wrapping.get_fsdp_hook_modules(model, fsdp_plan)
        for experts in wrapping.get_efsdp_modules(model, ep_plan):
            modules = list(experts) if isinstance(experts, torch.nn.ModuleList) else [experts]
            for module in modules:
                fully_shard(
                    module, mesh=mesh, mp_policy=wrapping.get_mixprecision_policy(fsdp_plan),
                    shard_placement_fn=lambda _: Shard(1),
                    offload_policy=CPUOffloadPolicy(pin_memory=True) if fsdp_plan.cpu_offload else None,
                    source_shard_infos={parameter: source_layouts[parameter] for parameter in module.parameters()},
                    hook_module=wrapping.find_hook_module(module, hook_modules),
                )
                module.set_gradient_scaling_factor(factor)
        source_layouts.clear()
        return model

    return [
        (partition, "distribute_experts_module", distribute_experts_module),
        (wrapping, "expert_fully_shard_modules", expert_fully_shard_modules),
        (parallelize, "expert_fully_shard_modules", expert_fully_shard_modules),
        # This alias is used only by isinstance guards in host optimizer grouping.
        # Torch's DTensor class and the actual optimizer implementation are intact.
        (optimizer, "DTensor", (TorchDTensor, DTensor)),
    ]
