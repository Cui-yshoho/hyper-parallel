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
"""Factories for the existing structure-preserving method replacement lifecycle."""

from collections.abc import Callable, Mapping
from operator import attrgetter
from typing import Any

import torch
from torch import nn

from hyper_parallel.components.functional.rotary_embedding import compose_rotary_frequencies
from hyper_parallel.models.replacement import method_replacement


@method_replacement
def bind_native_methods(
    module: nn.Module, method_fqn: str, original_method: Callable, context: Mapping[str, Any],
) -> Callable:
    """Bind configured eager methods before reusing the unchanged native entry point.

    Args:
        module: Native module owning the selected method.
        method_fqn: Fully qualified method selected by the replacement executor.
        original_method: Bound native method before replacement.
        context: Build context containing configured native bindings.
    """
    bindings = context["method_bindings"][method_fqn]
    resolved = {name: attrgetter(source)(module) for name, source in bindings.items()}
    if not all(callable(value) for value in resolved.values()):
        raise ValueError("Native method bindings must resolve to callables")
    for name in resolved:
        if not name.isidentifier() or name in module._modules or name == "forward":  # pylint: disable=protected-access
            raise ValueError(f"Invalid native method cache name {name!r}")
    for name, value in resolved.items():
        setattr(module, name, value)
    return original_method


@method_replacement
def video_rotary_frequencies(
    module: nn.Module, method_fqn: str, original_method: Callable, context: Mapping[str, Any],
) -> Callable:
    """Bind three-axis rotary table composition to an upstream video model method.

    Args:
        module: Native module owning the selected method.
        method_fqn: Fully qualified method selected by the replacement executor.
        original_method: Bound native method before replacement.
        context: Build context containing configured native bindings.
    """
    del method_fqn, original_method, context

    def frequencies(f: int, h: int, w: int) -> torch.Tensor:
        """Preserve the native temporal and spatial grid arguments.

        Args:
            f: Temporal grid size.
            h: Spatial grid height.
            w: Spatial grid width.
        """
        return compose_rotary_frequencies(module.freqs, (f, h, w))

    return frequencies
