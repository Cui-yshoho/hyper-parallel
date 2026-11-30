# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Host-independent checkpoint regressions for the MindSpeed-MM adapter."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_optimizer_state_dict

from hyper_parallel.integration.mindspeed_mm import checkpoint


class TestCheckpoint(unittest.TestCase):
    """Preserve optimizer group options when splitting a merged EP checkpoint."""

    def test_flat_group_prefix_matches_native_torch(self):
        """Native DCP expects param_groups, not Hyper's param_group prefix."""
        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=7.5e-6, foreach=False, fused=False)
        native = get_optimizer_state_dict(model, optimizer, options=StateDictOptions(flatten_optimizer_state_dict=True))
        actual = checkpoint._native_flat_optimizer_state(checkpoint._optimizer_state(model, optimizer))
        self.assertEqual(actual.keys(), native.keys())
        for name, expected in native.items():
            if isinstance(expected, torch.Tensor):
                torch.testing.assert_close(actual[name], expected, atol=0, rtol=0)
            else:
                self.assertEqual(actual[name], expected)

    def test_flat_restore_preserves_distinct_weight_decay_groups(self):
        """Per-parameter flat options must not merge decay and no-decay groups."""
        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.AdamW([
            {"params": [model.weight], "weight_decay": 0.1},
            {"params": [model.bias], "weight_decay": 0.0},
        ])
        saved = checkpoint._native_flat_optimizer_state(checkpoint._optimizer_state(model, optimizer))
        restored = checkpoint._unflatten_native_optimizer_state(model, optimizer, saved)
        self.assertEqual([group["weight_decay"] for group in restored["param_groups"]], [0.1, 0.0])
        self.assertEqual([group["params"] for group in restored["param_groups"]], [["weight"], ["bias"]])

    def test_merged_group_keeps_learning_rate_for_each_optimizer(self):
        """Flat checkpoints can merge groups belonging to different optimizers."""
        model = torch.nn.Linear(2, 2)
        weight_optimizer = torch.optim.AdamW([model.weight], lr=1e-3)
        bias_optimizer = torch.optim.AdamW([model.bias], lr=1e-3)
        optimizers = SimpleNamespace(optimizers_dict={"weight": weight_optimizer, "bias": bias_optimizer})
        host = SimpleNamespace(OptimizerState=object)
        bindings = checkpoint.build_checkpoint_bindings(host)
        setter = next(value for _, name, value in bindings if name == "set_optimizer_state_dict")
        saved = {"state": {}, "param_groups": [{"params": ["weight", "bias"], "lr": 7.5e-6}]}
        with patch.object(checkpoint, "set_optim_state_dict") as restore:
            setter(model, optimizers, saved)
        self.assertEqual(restore.call_count, 2)
        for call, parameter in zip(restore.call_args_list, ("weight", "bias")):
            group = call.args[2]["param_groups"]
            self.assertEqual(group, [{"params": [parameter], "lr": 7.5e-6}])
