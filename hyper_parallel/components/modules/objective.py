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
"""Expose an architecture's native objective through the shared training contract."""

from __future__ import annotations

from typing import Any

from torch import nn

from hyper_parallel.components.modules.policy import PolicyTrainingOutput
from hyper_parallel.trainer.config.target import Target


class ArchitectureTrainingModel(nn.Module):
    """Keep native architecture ownership while adapting its objective and metrics."""

    def __init__(
        self, architecture: nn.Module, config: Any, *, objective_kwargs: dict[str, Any] | None = None,
        metric_fields: dict[str, str] | None = None, condition: Target | None = None,
        optimizer: Target | None = None,
    ) -> None:
        """Attach the architecture and deferred condition and optimizer factories."""
        super().__init__()
        if not callable(getattr(architecture, "compute_loss", None)):
            raise ValueError("A training architecture must expose compute_loss")
        self.architecture = architecture
        self.config = config
        self.objective_kwargs = dict(objective_kwargs or {})
        self.metric_fields = dict(metric_fields or {})
        self.condition_factory = condition
        self.optimizer_factory = optimizer

    def forward(self, inputs: dict[str, Any]) -> PolicyTrainingOutput:
        """Run the native objective inside the sharded forward boundary.

        Args:
            inputs: Encoded keyword inputs to the native compute_loss method.
        """
        overlap = inputs.keys() & self.objective_kwargs.keys()
        if overlap:
            raise ValueError(f"Encoded inputs override configured objective arguments: {sorted(overlap)}")
        result = self.architecture.compute_loss(**inputs, **self.objective_kwargs)
        return PolicyTrainingOutput(result["loss"], {
            name: result[field].detach() for name, field in self.metric_fields.items()
        })

    def build_optimizer(self, **options: Any) -> Any:
        """Build the configured optimizer after the architecture has been sharded.

        Args:
            options: Runtime optimizer overrides supplied by the Trainer.
        """
        if self.optimizer_factory is None:
            raise ValueError("The native objective model has no configured optimizer factory")
        return self.optimizer_factory.build(model=self, **options)
