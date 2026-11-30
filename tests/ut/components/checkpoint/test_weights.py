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
"""Strict external weight restore and shared parameter preservation."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock

import torch
from safetensors.torch import save_file, save_model
from torch import nn

from hyper_parallel.models.embodied import restore_model_weights


class TestModelWeights(TestCase):
    """Keep native conversion and strict load errors visible to training callers."""

    def test_native_conversion_and_incompatible_keys(self) -> None:
        """Apply the configured conversion and propagate incompatible state dictionaries."""
        policy = nn.Linear(2, 1)
        policy.convert_weights = Mock(side_effect=lambda state: {"weight": state["native"], "bias": state["bias"]})
        with TemporaryDirectory() as directory:
            root = Path(directory)
            weight = torch.tensor([[3.0, 4.0]])
            save_file({"native": weight, "bias": torch.ones(1)}, root / "model.safetensors")
            restore_model_weights(policy, root / "model.safetensors", state_dict_transform="convert_weights")
            torch.testing.assert_close(policy.weight, weight)
            policy.convert_weights.assert_called_once()
            with self.assertRaisesRegex(RuntimeError, "state_dict"):
                restore_model_weights(policy, root / "model.safetensors")

    def test_safetensors_tied_parameters_restore_strictly(self) -> None:
        """Accept the shared tensor metadata emitted by native save_pretrained exporters."""
        source = nn.Module()
        source.first = nn.Linear(2, 2)
        source.second = source.first
        restored = nn.Module()
        restored.first = nn.Linear(2, 2)
        restored.second = restored.first
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.safetensors"
            save_model(source, checkpoint)
            parameter = restored.first.weight
            restore_model_weights(restored, directory, filename="model.safetensors")
        torch.testing.assert_close(restored.first.weight, source.first.weight)
        self.assertIs(restored.first.weight, parameter)
        self.assertIs(restored.second.weight, parameter)

    def test_native_restore_method_retains_upstream_strict_contract(self) -> None:
        """Delegate special native formats only when their checkpoint file is present."""
        model = nn.Linear(2, 2)
        model.load_checkpoint = Mock()
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "weights.safetensors"
            checkpoint.touch()
            restore_model_weights(model, checkpoint, load_method="load_checkpoint")
            model.load_checkpoint.assert_called_once_with(str(checkpoint), strict=True)
            with self.assertRaisesRegex(ValueError, "cannot be combined"):
                restore_model_weights(model, checkpoint, load_method="load_checkpoint", components={"head": "head"})

    def test_missing_weight_file_fails_before_native_method(self) -> None:
        """A missing file never triggers a native loader or modifies the receiving model."""
        model = nn.Linear(2, 2)
        model.load_checkpoint = Mock()
        with TemporaryDirectory() as directory, self.assertRaises(FileNotFoundError):
            restore_model_weights(model, Path(directory) / "missing", load_method="load_checkpoint")
        model.load_checkpoint.assert_not_called()
