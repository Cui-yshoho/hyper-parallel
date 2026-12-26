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

"""Small masked regression task for offline installation and restart checks."""

from pathlib import Path

import torch
from torch import nn


class Policy(nn.Linear):
    """Train a linear action predictor with variable supervision."""

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        """Return mean squared error over valid coordinates."""
        prediction = super().forward(inputs["state"])
        error = (prediction - inputs["action"]).square()
        return error[inputs["mask"]].mean(), {}


class Recipe:
    """Deterministic synthetic data with a stochastic training perturbation."""

    count_name = "valid_action_elements"

    def __init__(self, cfg: dict, device: torch.device):
        self.device = device
        self.model = Policy(8, 4).to(device)
        self.dataset = range(64)

    def host_batch(self, samples: list) -> tuple[dict, int]:
        """Build a small batch entirely offline."""
        ids = torch.tensor(samples)
        state = (ids[:, None] + torch.arange(8)).float().sin()
        mask = torch.arange(4) <= ids[:, None] % 4
        data = {"state": state + torch.stack([torch.randn_like(row) for row in state]) * 0.01, "action": state[:, :4] * 2, "mask": mask}
        return data, int(mask.sum())

    def batch(self, samples: list) -> tuple[dict, int]:
        """Move the synthetic batch synchronously."""
        data, count = self.host_batch(samples)
        return {k: v.to(self.device) for k, v in data.items()}, count

    def optimizer(self, model: nn.Module) -> torch.optim.Optimizer:
        """Use a portable AdamW implementation."""
        return torch.optim.AdamW(model.parameters(), lr=0.01, foreach=False)

    def export(self, state: dict, path: Path, step: int) -> None:
        """Save a plain state dict."""
        torch.save(state, path / "policy.pt")
