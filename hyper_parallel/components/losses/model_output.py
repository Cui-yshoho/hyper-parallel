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
"""Loss module that reads the loss produced by a model."""

__all__ = ["MaskedModelOutputLoss", "ModelOutputLoss"]

import math
from collections.abc import Mapping
from typing import Any, Dict, Optional, Union

# AutoModels loss components implement the Transformers/PyTorch Trainer API.
import torch

from hyper_parallel.data.constants import IGNORE_INDEX


def _model_loss(model_output: Any) -> Any:
    """Read a native loss attribute, mapping entry, or leading tuple element."""
    if isinstance(model_output, Mapping):
        return model_output["loss"]
    if hasattr(model_output, "loss"):
        return model_output.loss
    if isinstance(model_output, tuple):
        return model_output[0]
    raise TypeError("Model output must expose loss through an attribute, mapping, or tuple")


class ModelOutputLoss(torch.nn.Module):
    """Read the native loss from an object, mapping or tuple output."""

    def forward(  # pylint: disable=unused-argument
        self,
        *,
        model_output: Any,
        labels: Optional[torch.Tensor],
        valid_token_count: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """Read the model-computed loss.

        Args:
            model_output: Native output containing an object or mapping loss, or a leading tuple loss.
            labels: Unshifted labels used by legacy callers that do not supply
                an aligned token count.
            valid_token_count: Trainer count after target alignment and masking.
                When omitted, preserve the legacy unshifted-label convention.

        Returns:
            The native loss tensor or named loss mapping.
        """
        local_loss = _model_loss(model_output)
        if not isinstance(local_loss, torch.Tensor):
            return local_loss

        # Packed inputs may already be shifted: dropping their first target
        # again can erase the only supervised token on a CP shard. Trainer owns
        # target alignment, so use its count whenever it is available.
        if valid_token_count is not None:
            has_valid_labels = valid_token_count > 0
        elif labels is not None:
            has_valid_labels = labels[..., 1:].ne(IGNORE_INDEX).any()
        else:
            return local_loss
        local_loss = torch.where(has_valid_labels, local_loss, torch.zeros_like(local_loss))

        return local_loss


class MaskedModelOutputLoss(torch.nn.Module):
    """Weight a native mean loss by its supervision count across micro-batches and ranks."""

    preserve_single_microbatch_loss = True

    def __init__(
        self, mask_field: Optional[str], loss_family: str, *, count_field: Optional[str] = None, count_ndim: int = 2,
    ) -> None:
        """Select masked elements or leading tensor dimensions for supervision counting."""
        super().__init__()
        if (mask_field is None) == (count_field is None):
            raise ValueError("Select exactly one supervision mask field or unmasked count field")
        if count_ndim < 1:
            raise ValueError("count_ndim must be positive")
        self.mask_field = mask_field
        self.count_field = count_field
        self.count_ndim = count_ndim
        self.loss_name = f"{loss_family}_loss"
        self.count_name = f"{loss_family}_tokens"

    def count_loss_units(self, loss_inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Count supervised elements using a mask or the configured tensor dimensions.

        Args:
            loss_inputs: Fields used by the configured loss.
        """
        if self.mask_field is not None:
            count = loss_inputs[self.mask_field].count_nonzero()
        else:
            reference = loss_inputs[self.count_field]
            if reference.ndim < self.count_ndim:
                raise ValueError("The supervision count field has fewer dimensions than count_ndim")
            count = reference.new_tensor(math.prod(reference.shape[:self.count_ndim]), dtype=torch.int64)
        return {self.count_name: count}

    def forward(
        self, model_output: Any, labels: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """Read the native mean computed over the same supervision mask.

        Args:
            model_output: Native object, mapping or tuple containing the model-computed mean loss.
            labels: Optional Trainer labels.
        """
        del labels
        return {self.loss_name: _model_loss(model_output)}
