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
"""Reuse model-owned frozen encoders in the DiT condition stage."""

from __future__ import annotations

from collections.abc import Callable
from operator import attrgetter
from typing import Any

import torch
from torch import nn

from hyper_parallel.trainer.config.resolver import import_target


class EncodedCondition(nn.Module):
    """Encode native sample lists without registering model parameters a second time."""

    def __init__(
        self, encode: Callable, encoders: tuple[nn.Module, ...], device: torch.device, *,
        collate_fn: Callable, offload: bool = True,
    ) -> None:
        """Bind existing frozen encoders and the native input collation callable."""
        super().__init__()
        if not callable(encode) or isinstance(encode, nn.Module):
            raise ValueError("The native condition encoding method must be a bound callable")
        if not callable(collate_fn) or isinstance(collate_fn, nn.Module):
            raise ValueError("The native condition collator must be a callable function")
        if any(parameter.requires_grad for encoder in encoders for parameter in encoder.parameters()):
            raise ValueError("Condition encoders must be frozen before building the condition stage")
        self.encode = encode
        self.encoders = encoders
        self.collate_fn = collate_fn
        self.device = device
        self.offload = offload

    @torch.no_grad()
    def get_condition(self, samples: list[dict[str, Any]], **_: Any) -> dict[str, Any]:
        """Encode one micro-batch and restore offloaded encoders even after failure.

        Args:
            samples: Native samples from the shared DiT batch reader.
        """
        try:
            if self.offload:
                for encoder in self.encoders:
                    encoder.to(device=self.device)
            return {"inputs": self.encode(self.collate_fn(samples))}
        finally:
            if self.offload:
                for encoder in self.encoders:
                    encoder.to(device="cpu")

    @staticmethod
    def process_condition(**condition: Any) -> dict[str, Any]:
        """Pass encoded condition fields to the model forward."""
        return condition


def build_encoded_condition(
    model: nn.Module, device: torch.device, encode_method: str, encoder_paths: list[str], *,
    collate_fn: str, offload: bool = True,
) -> EncodedCondition:
    """Resolve native encoding and frozen modules from an already restored model.

    Args:
        model: Restored training model owning all encoder parameters.
        device: Device used for condition encoding.
        encode_method: Dotted path to the model's bound native encoding method.
        encoder_paths: Model submodule paths for frozen encoders.
        collate_fn: Import path of the native sample collation function.
        offload: Move frozen encoders back to CPU after each condition call.
    """
    encode = attrgetter(encode_method)(model)
    encoders = tuple(model.get_submodule(path) for path in encoder_paths)
    collate = import_target(collate_fn, location="condition.collate_fn")
    return EncodedCondition(encode, encoders, device, collate_fn=collate, offload=offload)


class NativeConditionProvider:
    """Build the configured condition component through the existing DiT provider hook."""

    @staticmethod
    def build_condition_model(*, model: nn.Module, device: torch.device, **_: Any) -> EncodedCondition:
        """Reuse the model's deferred condition factory after model construction.

        Args:
            model: Restored model carrying its condition factory.
            device: Trainer device for condition encoding.
        """
        if model.condition_factory is None:
            raise ValueError("The native condition provider requires a condition factory")
        return model.condition_factory.build(model=model, device=device)
