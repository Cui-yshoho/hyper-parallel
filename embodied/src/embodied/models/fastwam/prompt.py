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


"""Online FastWAM prompt encoding with immutable host weights."""

import time
from itertools import chain

import torch

from ..conditioning import place_encoders


class PromptEncoder(torch.nn.Module):
    """Expose just the frozen text module to functional_call, keeping FastWAM's prompt logic."""

    def __init__(self, policy: torch.nn.Module, device: torch.device, resident: list[str]):
        super().__init__()
        self.text_encoder = policy.text_encoder
        # Resolve the method at call time so hooks installed after recipe construction see every prompt.
        self.encode_prompt = lambda prompts: policy.encode_prompt(prompts)
        self.device = device
        self.offloaded = bool(place_encoders({"text_encoder": self.text_encoder}, resident, device))

    def forward(self, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Use the original tokenizer, text encoder and padding convention."""
        return self.encode_prompt(prompts)

    @torch.no_grad()
    def encode(self, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """Discard the temporary device weights after each call without copying them back."""
        timings = {}
        start = time.perf_counter()
        if self.offloaded:
            # The bound method reads this same module. functional_call restores its CPU
            # parameters and buffers on exit, including when tokenization or encoding fails.
            state = {name: value.to(self.device)
                     for name, value in chain(self.named_parameters(), self.named_buffers())}
            timings["text_encoder_to_device_host_ms"] = (time.perf_counter() - start) * 1000
            start = time.perf_counter()
            context, mask = torch.func.functional_call(self, state, (prompts,), strict=True)
        else:
            context, mask = self.encode_prompt(prompts)
        timings["conditioning_host_ms"] = (time.perf_counter() - start) * 1000
        return context, mask, timings
