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
"""Native policy calls preserve output, hooks and the checkpoint namespace."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import torch
from torch import nn

from hyper_parallel.components.modules.policy import PolicyTrainingModel


class TestPolicyTrainingModel(TestCase):
    """Exercise the calling component without a model-library dependency."""

    def test_native_output_and_parameter_ownership(self) -> None:
        """Return the native output and retain names used by existing training checkpoints."""
        policy = nn.Linear(1, 1)
        native_output = (policy.weight.square().sum(), {"metric": 2.0})
        policy.forward = Mock(return_value=native_output)
        config = SimpleNamespace()
        model = PolicyTrainingModel(policy, config)
        batch = {"action": torch.ones(1)}
        calls = []
        with policy.register_forward_pre_hook(lambda _, args: calls.append(args)):
            output = model(batch, use_cache=False)
        self.assertIs(output, native_output)
        self.assertIs(model.config, config)
        self.assertEqual(len(calls), 1)
        policy.forward.assert_called_once_with(batch)
        self.assertEqual(set(model.state_dict()), {"policy.weight", "policy.bias"})

    def test_ambiguous_inputs_and_cache_fail_before_forward(self) -> None:
        """Reject incompatible Trainer inputs before invoking the policy."""
        policy = nn.Linear(1, 1)
        policy.forward = Mock()
        model = PolicyTrainingModel(policy, SimpleNamespace())
        with self.assertRaisesRegex(ValueError, "either a batch or named fields"):
            model({"action": torch.ones(1)}, action=torch.ones(1))
        with self.assertRaisesRegex(ValueError, "decoding cache"):
            model({}, use_cache=True)
        policy.forward.assert_not_called()

    def test_selected_modules_and_native_metrics(self) -> None:
        """Keep encoders frozen while preserving gradients through the native tuple loss."""
        policy = nn.Module()
        policy.encoder = nn.Linear(2, 2)
        policy.head = nn.Linear(2, 1)
        loss = policy.head.weight.square().sum()
        policy.forward = Mock(return_value=(loss, {"loss": loss, "accuracy": 0.5}))
        model = PolicyTrainingModel(
            policy, SimpleNamespace(), input_field="sample", trainable_modules=("head",), report_metrics=True,
        )
        batch = {"action": torch.ones(1)}
        output = model(sample=batch)
        self.assertIs(output.loss, loss)
        self.assertFalse(output.extra_metrics["loss"].requires_grad)
        self.assertEqual(output.extra_metrics["accuracy"].item(), 0.5)
        self.assertTrue(policy.head.training)
        self.assertFalse(policy.encoder.training)
        self.assertFalse(policy.encoder.weight.requires_grad)
        self.assertTrue(policy.head.weight.requires_grad)
        output.loss.backward()
        self.assertIsNotNone(policy.head.weight.grad)
        policy.forward.assert_called_once_with(batch)
        model.eval()
        self.assertFalse(policy.head.training)
        model.train()
        self.assertTrue(policy.head.training)
        self.assertFalse(policy.encoder.training)
