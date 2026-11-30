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
"""Native construction composes independent factory, weights and forward adapter targets."""

import sys
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import torch
from torch import nn

from hyper_parallel.components.modules.policy import PolicyTrainingModel
from hyper_parallel.models.embodied import build_lerobot_policy_model, build_model_from_yaml
from hyper_parallel.models.embodied import materialize_model, restore_model_weights
from hyper_parallel.trainer.config.target import Target


class TestNativeLoader(TestCase):
    """Exercise the full native loader without upstream model weights."""

    def test_component_restore_and_factory_overrides(self) -> None:
        """Resolve interpolations after overrides and restore only the declared components."""
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config_file = root / "model.yaml"
            config_file.write_text("_target_: native.Factory\nwidth: 2\ncopy_width: ${model.width}\n")
            checkpoint = root / "model.pt"
            reference = nn.Linear(3, 3)
            torch.save({"weights": reference.state_dict()}, checkpoint)
            policy = nn.Module()
            policy.head = nn.Linear(3, 3)
            policy.encoder = nn.Linear(3, 3)
            factory = Mock(return_value=policy)
            factory_target = Target(
                build_model_from_yaml, target_path="hyper_parallel.models.embodied.build_model_from_yaml",
                config_files={"model": str(config_file)}, overrides={"width": 3},
            )
            weights = Target(restore_model_weights,
                             target_path="hyper_parallel.models.embodied.restore_model_weights",
                             checkpoint=str(checkpoint), components={"head": "weights"})
            adapter = Target(PolicyTrainingModel,
                             target_path="hyper_parallel.components.modules.policy.PolicyTrainingModel",
                             trainable_modules=("head",))
            with patch("hyper_parallel.models.embodied.import_target", return_value=factory):
                model = materialize_model(factory_target, torch.device("cpu"), dtype="bfloat16",
                                          model_path="0", config_path="1", weights=weights, adapter=adapter)
            factory.assert_called_once_with(width=3, copy_width=3, device="cpu", model_dtype=torch.bfloat16)
            torch.testing.assert_close(model.policy.head.weight, reference.weight)
            self.assertFalse(model.policy.encoder.weight.requires_grad)
            self.assertFalse(model.policy.encoder.training)
            torch.save({"weights": {"weight": reference.weight}}, checkpoint)
            with patch("hyper_parallel.models.embodied.import_target", return_value=factory):
                with self.assertRaisesRegex(RuntimeError, "Missing key"):
                    materialize_model(factory_target, torch.device("cpu"), dtype="bfloat16",
                                      model_path="0", config_path="1", weights=weights, adapter=adapter)


class TestRegisteredPolicyFactory(TestCase):
    """Keep registration and native feature resolution separate from weight restoration."""

    def test_native_factory_uses_metadata_with_deferred_policy_weights(self) -> None:
        """Pass data-owned metadata directly to the native constructor."""
        config = SimpleNamespace(type="groot")
        metadata = object()
        policy = nn.Linear(2, 2)
        factory = SimpleNamespace(make_policy=Mock(return_value=policy), get_policy_class=Mock())
        with patch.dict(sys.modules, {"lerobot.policies.factory": factory}):
            self.assertIs(build_lerobot_policy_model(config, metadata), policy)
        factory.make_policy.assert_called_once_with(config, ds_meta=metadata, defer_weight_load=True)
        factory.get_policy_class.assert_not_called()

    def test_saved_features_construct_registered_policy_without_dataset(self) -> None:
        """Policies with saved features need only their native configuration."""
        config = SimpleNamespace(type="pi05")
        constructor = Mock(return_value=nn.Linear(2, 2))
        factory = SimpleNamespace(make_policy=Mock(), get_policy_class=Mock(return_value=constructor))
        with patch.dict(sys.modules, {"lerobot.policies.factory": factory}):
            self.assertIs(build_lerobot_policy_model(config), constructor.return_value)
        factory.get_policy_class.assert_called_once_with("pi05")
        constructor.assert_called_once_with(config)
        factory.make_policy.assert_not_called()
