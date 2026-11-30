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
"""Canonical checkpoint aliases preserve native shared expert references."""

from types import SimpleNamespace
from unittest import TestCase

import torch
from torch import nn

from hyper_parallel.components.modules.policy import PolicyTrainingModel


class TestStateDictAliases(TestCase):
    """Check that a shared expert has one storage entry in the training state."""

    def test_save_and_strict_restore_of_aliased_experts(self) -> None:
        """Use one MoT namespace and restore both native expert references."""
        policy = nn.Module()
        policy.video_expert = nn.Linear(2, 2)
        policy.action_expert = nn.Linear(2, 2)
        policy.mot = nn.Module()
        policy.mot.mixtures = nn.ModuleDict({"video": policy.video_expert, "action": policy.action_expert})
        policy.dit = policy.mot
        policy.proprio_encoder = nn.Linear(2, 2)
        policy.device = torch.device("cpu")
        policy.vae = SimpleNamespace(model=SimpleNamespace(encode=nn.Identity()))
        model = PolicyTrainingModel(policy, SimpleNamespace(), trainable_modules=("dit", "proprio_encoder"))
        legacy = {name: value.clone() for name, value in model.state_dict().items()}
        model = PolicyTrainingModel(
            policy, SimpleNamespace(), trainable_modules=("dit", "proprio_encoder"),
            state_dict_aliases={
                "policy.dit.": "policy.mot.", "policy.video_expert.": "policy.mot.mixtures.video.",
                "policy.action_expert.": "policy.mot.mixtures.action.",
            },
        )
        state = {name: value.clone() for name, value in model.state_dict().items()}

        expected = {
            f"policy.{name}.{field}"
            for name in ("mot.mixtures.video", "mot.mixtures.action", "proprio_encoder")
            for field in ("weight", "bias")
        }
        self.assertEqual(set(state), expected)
        with torch.no_grad():
            policy.video_expert.weight.zero_()
            policy.action_expert.bias.zero_()
        model.load_state_dict(state, strict=True)

        torch.testing.assert_close(policy.video_expert.weight, state["policy.mot.mixtures.video.weight"])
        torch.testing.assert_close(policy.action_expert.bias, state["policy.mot.mixtures.action.bias"])
        self.assertIs(policy.dit, policy.mot)
        model.load_state_dict(legacy, strict=True)
        parent = nn.Module()
        parent.model = model
        nested = parent.state_dict()
        self.assertEqual(set(nested), {f"model.{name}" for name in expected})
        parent.load_state_dict(nested, strict=True)
