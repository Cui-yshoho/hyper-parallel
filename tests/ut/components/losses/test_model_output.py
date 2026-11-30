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
"""Read native policy and Transformers losses through the same components."""

from types import SimpleNamespace
from unittest import TestCase

import torch

from hyper_parallel.components.losses.model_output import MaskedModelOutputLoss, ModelOutputLoss


class TestNativeModelOutput(TestCase):
    """Preserve the native differentiable loss for all supported output containers."""

    def test_native_loss_containers_preserve_gradients(self) -> None:
        """Attribute, mapping and tuple outputs retain the same supervision scaling."""
        for container in (lambda loss: SimpleNamespace(loss=loss), lambda loss: {"loss": loss},
                          lambda loss: (loss, {"native_metric": 4.0})):
            with self.subTest(container=container):
                weight = torch.tensor(2.0, requires_grad=True)
                loss = weight.square()
                output = container(loss)
                self.assertIs(ModelOutputLoss()(model_output=output, labels=None), loss)
                masked = MaskedModelOutputLoss("action_mask", "action")
                self.assertIs(masked(output)["action_loss"], loss)
                masked(output)["action_loss"].backward()
                torch.testing.assert_close(weight.grad, torch.tensor(4.0))


class TestChunkLossCount(TestCase):
    """Count the native full-chunk objective without manufacturing a mask."""

    def test_action_chunk_count(self) -> None:
        """Match the previous full B,T mask even when actions contain padded zeros."""
        loss_fn = MaskedModelOutputLoss(mask_field=None, loss_family="action", count_field="action")
        action = torch.zeros(2, 5, 7)
        self.assertEqual(loss_fn.count_loss_units({"action": action})["action_tokens"].item(), 10)
        with self.assertRaisesRegex(ValueError, "fewer dimensions"):
            loss_fn.count_loss_units({"action": torch.zeros(7)})
