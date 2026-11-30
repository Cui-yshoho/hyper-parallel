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
"""MindSpeed-MM DCP transport using Hyper-owned sharded state helpers."""

from typing import Any

import torch
from torch.distributed.tensor import DTensor as TorchDTensor

from hyper_parallel import DTensor
from hyper_parallel.core.fully_shard.state_dict_utils import (
    _flatten_optim_state_dict,
    get_optim_state_dict,
    set_optim_state_dict,
)
from hyper_parallel.integration.torch import get_model_state_dict, set_model_state_dict
from hyper_parallel.integration.torch.dtensor import from_torch_view, to_torch_view


def _native_flat_optimizer_state(state: dict) -> dict:
    """Use Torch's plural param_groups prefix, not Hyper's internal flat spelling."""
    return {
        ("param_groups." + key[len("param_group."):] if key.startswith("param_group.") else key): value
        for key, value in _flatten_optim_state_dict(state).items()
    }


def _unflatten_native_optimizer_state(model: torch.nn.Module, optimizer: Any, state: dict) -> dict:
    """Restore FQN entries using the host optimizer's actual parameter groups."""
    restored = _optimizer_state(model, optimizer)
    restored["state"] = {}
    for group in restored["param_groups"]:
        saved_fields = None
        for name in group["params"]:
            state_prefix, group_prefix = f"state.{name}.", f"param_groups.{name}."
            entries = {key[len(state_prefix):]: value for key, value in state.items() if key.startswith(state_prefix)}
            if entries:
                restored["state"][name] = entries
            fields = {key[len(group_prefix):]: value for key, value in state.items() if key.startswith(group_prefix)}
            if saved_fields is not None and fields != saved_fields:
                raise ValueError("Checkpoint options disagree within a target optimizer parameter group.")
            saved_fields = fields
        group.update(saved_fields or {})
    return restored


def build_hf_loading_binding(module: Any) -> tuple:
    """Expose a detached storage-sharing target before the native reader drops .data."""
    original = module._target_tensor  # pylint: disable=protected-access

    def target_tensor(model: torch.nn.Module, name: str) -> torch.Tensor:
        """Keep native HF transforms/readers while preserving Hyper shard coordinates."""
        leaf, local_name = module._resolve_leaf(model, name)  # pylint: disable=protected-access
        parameter = leaf._parameters.get(local_name)  # pylint: disable=protected-access
        if isinstance(parameter, DTensor):
            return to_torch_view(parameter)
        return original(model, name)

    return module, "_target_tensor", target_tensor


def _optimizer_state(model: torch.nn.Module, optimizer: Any, checkpoint_keys: Any = None) -> dict:
    """Describe local moments with their parameter's global checkpoint layout."""
    members = getattr(optimizer, "optimizers_dict", None)
    if members is not None:
        merged = {"state": {}, "param_groups": []}
        for member in members.values():
            part = _optimizer_state(model, member, checkpoint_keys)
            if merged["state"].keys() & part["state"].keys():
                raise ValueError("Expert and non-expert optimizer states must be disjoint.")
            merged["state"].update(part["state"])
            merged["param_groups"].extend(part["param_groups"])
        return merged
    state = get_optim_state_dict(model, optimizer)
    parameters = dict(model.named_parameters())
    if checkpoint_keys is not None:
        groups = {id(parameter): group for group in optimizer.param_groups for parameter in group["params"]}
        for name, parameter in parameters.items():
            if id(parameter) not in groups:
                continue
            prefix = f"optimizer.state.{name}."
            if f"{prefix}step" not in checkpoint_keys:
                continue
            local = parameter.to_local() if isinstance(parameter, DTensor) else parameter
            group = groups[id(parameter)]
            fields = ("exp_avg", "exp_avg_sq", "max_exp_avg_sq")
            entries = {key: torch.zeros_like(local) for key in fields if f"{prefix}{key}" in checkpoint_keys}
            entries["step"] = torch.zeros((), device=local.device if group.get("fused") else "cpu")
            state["state"][name] = entries
    for name, entries in state["state"].items():
        parameter = parameters[name]
        for key, value in tuple(entries.items()):
            if not isinstance(value, torch.Tensor) or value.ndim == 0 or not isinstance(parameter, DTensor):
                continue
            local = value.to_local() if isinstance(value, DTensor) else value
            view = DTensor.from_local(
                local, parameter.device_mesh, parameter.placements,
                shape=parameter.shape, stride=parameter.layout.tensor_stride,
            )
            entries[key] = to_torch_view(view)
    return state


def build_checkpoint_bindings(module: Any) -> list:
    """Keep the native DCP orchestration, replacing only tensor state boundaries.

    Args:
        module: MindSpeed-MM's loaded dcp_checkpointer module.
    """
    native_state = module.OptimizerState

    class OptimizerState(native_state):
        """Prepare only moment entries actually present in a fresh-process load."""

        def __init__(self, model: torch.nn.Module, optimizer: Any) -> None:
            super().__init__(model, optimizer)
            # Use the same transport boundary for native single/MultiOptimizer;
            # do not let MultiOptimizer bypass it with raw Hyper shards.
            self.should_ep_aware = False

        def _prepare_optimizer_load(self, storage_reader: Any) -> None:
            keys = storage_reader.read_metadata().state_dict_metadata
            self._load_template = _optimizer_state(self.model, self.optimizer, keys)
            if any(key.startswith("optimizer.param_groups.") for key in keys):
                self._load_template = _native_flat_optimizer_state(self._load_template)

        def state_dict(self) -> dict:
            """Keep the host MultiOptimizer's flat checkpoint schema."""
            state = super().state_dict()
            if self._load_template is None and hasattr(self.optimizer, "optimizers_dict"):
                return _native_flat_optimizer_state(state)
            return state

        def load_state_dict(self, state_dict: dict) -> None:
            """Accept the native flat schema and earlier nested transport states."""
            if "state" not in state_dict:
                state_dict = _unflatten_native_optimizer_state(self.model, self.optimizer, state_dict)
            super().load_state_dict(state_dict)

    def get_optimizer_state_dict(model: torch.nn.Module, optimizers: Any) -> dict:
        """Expose layout-aware moments to native DCP without modifying live state."""
        return _optimizer_state(model, optimizers)

    def set_optimizer_state_dict(model: torch.nn.Module, optimizers: Any, optim_state_dict: dict) -> None:
        """Restore checkpoint views into the existing optimizer's parameter identities."""
        parameters = dict(model.named_parameters())
        members = getattr(optimizers, "optimizers_dict", None)
        if members is not None:
            names = {id(parameter): name for name, parameter in parameters.items()}
            for member in members.values():
                owned = {names[id(parameter)] for group in member.param_groups for parameter in group["params"]}
                part = {
                    "state": {name: entries for name, entries in optim_state_dict["state"].items() if name in owned},
                    "param_groups": [
                        dict(group, params=[name for name in group["params"] if name in owned])
                        for group in optim_state_dict["param_groups"] if owned.intersection(group["params"])
                    ],
                }
                set_optimizer_state_dict(model, member, part)
            return
        for name, entries in optim_state_dict["state"].items():
            for key, value in tuple(entries.items()):
                if isinstance(value, TorchDTensor):
                    entries[key] = from_torch_view(value, reference=parameters[name])
        set_optim_state_dict(model, optimizers, optim_state_dict)

    return [
        (module, "get_model_state_dict", get_model_state_dict),
        (module, "set_model_state_dict", set_model_state_dict),
        (module, "get_optimizer_state_dict", get_optimizer_state_dict),
        (module, "set_optimizer_state_dict", set_optimizer_state_dict),
        (module, "OptimizerState", OptimizerState),
    ]
