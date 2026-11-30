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
"""Invoke native batch-based policies through the shared Trainer contract."""

from __future__ import annotations

from typing import Any, NamedTuple

import torch
from torch import nn


class PolicyTrainingOutput(NamedTuple):
    """Native loss and detached metrics consumed by the shared Trainer."""

    loss: torch.Tensor
    extra_metrics: dict[str, torch.Tensor]


class PolicyTrainingModel(nn.Module):
    """Retain native policy parameters and expose its loss through the Trainer contract."""

    def __init__(
        self, policy: nn.Module, config: Any, *, input_field: str | None = None,
        trainable_modules: tuple[str, ...] | None = None, report_metrics: bool = False,
        state_dict_aliases: dict[str, str] | None = None,
    ) -> None:
        """Attach the native policy and its serializable training configuration."""
        super().__init__()
        self.policy = policy
        self.config = config
        self.input_field = input_field
        self.trainable_modules = trainable_modules
        self.report_metrics = report_metrics
        if state_dict_aliases:
            self._configure_state_dict_aliases(state_dict_aliases)
        if trainable_modules is not None:
            modules = [self.policy.get_submodule(name) for name in trainable_modules]
            self.policy.requires_grad_(False)
            for module in modules:
                module.requires_grad_(True)
            self.train()

    def _configure_state_dict_aliases(self, aliases: dict[str, str]) -> None:
        """Keep one checkpoint namespace for each explicitly shared policy submodule."""
        aliases = dict(aliases)
        for alias, canonical in aliases.items():
            if not alias.endswith(".") or not canonical.endswith(".") or alias == canonical:
                raise ValueError("State dictionary alias prefixes must be distinct and end in a dot")
            if any(canonical.startswith(other) for other in aliases):
                raise ValueError("Canonical namespaces must be outside all alias namespaces")
            if self.get_submodule(alias[:-1]) is not self.get_submodule(canonical[:-1]):
                raise ValueError(f"State dictionary alias {alias!r} must reference the canonical module {canonical!r}")

        def _save(_module: nn.Module, state: dict[str, Any], prefix: str, _metadata: dict[str, Any]) -> None:
            """Drop duplicate keys after the policy's complete state dict is assembled."""
            alias_prefixes = tuple(prefix + alias for alias in aliases)
            for name in tuple(state):
                if name.startswith(alias_prefixes):
                    del state[name]

        def _load(
            _module: nn.Module, state: dict[str, Any], prefix: str, _metadata: dict[str, Any], *_: Any,
        ) -> None:
            """Fill missing aliases for strict restore and retain explicitly saved legacy keys."""
            for alias, canonical in aliases.items():
                canonical_prefix = prefix + canonical
                for name in tuple(state):
                    if name.startswith(canonical_prefix):
                        state.setdefault(prefix + alias + name.removeprefix(canonical_prefix), state[name])

        self.register_state_dict_post_hook(_save)
        self.register_load_state_dict_pre_hook(_load)

    def train(self, mode: bool = True) -> "PolicyTrainingModel":
        """Keep frozen encoders in evaluation mode when trainable modules are selected.

        Args:
            mode: Requested training mode for the trainable policy modules.
        """
        super().train(mode)
        if self.trainable_modules is not None:
            self.policy.eval()
            for name in self.trainable_modules:
                self.policy.get_submodule(name).train(mode)
        return self

    def forward(
        self, batch: dict[str, Any] | None = None, *, use_cache: bool = False, **fields: Any,
    ) -> Any:
        """Invoke the policy once with one processed batch.

        Args:
            batch: Processed native policy inputs.
            use_cache: Whether a decoding cache was requested.
            fields: Processed inputs supplied as named fields.
        """
        if use_cache:
            raise ValueError("Policy training does not support a decoding cache")
        if self.input_field is not None and batch is None:
            batch = fields.pop(self.input_field)
        if batch is not None and fields:
            raise ValueError("Pass policy inputs as either a batch or named fields")
        output = self.policy(fields if batch is None else batch)
        if not self.report_metrics:
            return output
        loss, metrics = output
        return PolicyTrainingOutput(loss, {
            name: value.detach() if torch.is_tensor(value) else loss.detach().new_tensor(value)
            for name, value in metrics.items()
        })

    def build_optimizer(self) -> torch.optim.Optimizer:
        """Build an explicitly requested native policy optimizer."""
        return self.policy.config.get_optimizer_preset().build(self.policy.get_optim_params())
