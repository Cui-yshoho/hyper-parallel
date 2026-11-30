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
"""Composable policy action queues and observation-field mapping."""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

from hyper_parallel.trainer.config.target import Target


class ActionChunkPolicy:
    """Execute a configured prefix of each predicted action chunk."""

    def __init__(self, predictor: Target, execution_horizon: int) -> None:
        """Bind a native chunk predictor and its replanning interval."""
        if execution_horizon < 1:
            raise ValueError("Action execution horizon must be positive")
        self.predictor = predictor.build()
        self.execution_horizon = execution_horizon
        self.pending_actions: deque[np.ndarray] = deque()

    def reset(self) -> None:
        """Discard queued actions and reset native inference state."""
        self.pending_actions.clear()
        self.predictor.reset()

    def act(self, observation: dict[str, Any], instruction: str) -> np.ndarray:
        """Predict a new chunk when the execution queue becomes empty.

        Args:
            observation: Current simulator observation.
            instruction: Task instruction.
        """
        if not self.pending_actions:
            actions = np.asarray(self.predictor.predict_actions(observation, instruction))
            if actions.ndim != 2 or len(actions) < self.execution_horizon:
                raise ValueError("Predicted action chunk must cover the configured execution horizon")
            self.pending_actions.extend(actions[:self.execution_horizon].copy())
        return self.pending_actions.popleft()

    def close(self) -> None:
        """Release inference resources and discard pending actions."""
        try:
            self.predictor.close()
        finally:
            self.pending_actions.clear()


class ObservationMappedPolicy:
    """Map nested simulator observation fields to a native policy's input names."""

    def __init__(self, policy: Target, field_map: dict[str, list[str]]) -> None:
        """Bind a policy and explicit source paths for each native observation field."""
        if not field_map or any(not path for path in field_map.values()):
            raise ValueError("Observation mappings require nonempty source paths")
        self.field_map = {name: tuple(path) for name, path in field_map.items()}
        self.policy = policy.build()

    def reset(self) -> None:
        """Reset the underlying native policy."""
        self.policy.reset()

    def act(self, observation: dict[str, Any], instruction: str) -> np.ndarray:
        """Project simulator fields before calling the native policy.

        Args:
            observation: Nested simulator observation.
            instruction: Task instruction.
        """
        inputs = {}
        for name, path in self.field_map.items():
            value = observation
            for key in path:
                value = value[key]
            inputs[name] = value
        return self.policy.act(inputs, instruction)

    def close(self) -> None:
        """Release the underlying native policy."""
        self.policy.close()
