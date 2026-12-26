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

"""Offline checks for the sharded DROID executor integration."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch


class TestCosmosNano(unittest.TestCase):
    """Exercise the interface without requiring NVIDIA's runtime."""

    def test_packed_rank_assignment(self):
        """Avoid accidental reshuffling of already partitioned NVIDIA windows."""
        from embodied.models.cosmos3_nano.model import PackedWindows

        with patch("torch.distributed.get_rank", return_value=3), \
                patch("torch.distributed.get_world_size", return_value=8):
            windows = PackedWindows(["first", "second"], 2)
            self.assertEqual(len(windows), 16)
            with self.assertRaises(IndexError):
                windows[0]
            self.assertEqual(windows[3], "first")
            self.assertEqual(windows[11], "second")
            with self.assertRaises(IndexError):
                windows[19]

    def test_base_restore_keeps_action_initialization(self):
        """Load all shared layers and keep newly initialized action weights untouched."""
        from embodied.models.cosmos3_nano.model import restore

        pipeline = SimpleNamespace(net=torch.nn.Module(), config=SimpleNamespace(ema=SimpleNamespace(enabled=False)))
        pipeline.net.action2llm = torch.nn.Linear(3, 2, bias=False)
        pipeline.net.shared = torch.nn.Linear(3, 2, bias=False)
        head = pipeline.net.action2llm.weight.detach().clone()

        def load(state, checkpoint_id):
            self.assertEqual(set(state), {"net.shared.weight"})
            self.assertEqual(checkpoint_id, Path("checkpoint/model"))
            state["net.shared.weight"].fill_(1)

        with patch("torch.distributed.checkpoint.load", side_effect=load):
            restore(pipeline, Path("checkpoint"), ["action2llm"])
        torch.testing.assert_close(pipeline.net.action2llm.weight, head)
        torch.testing.assert_close(pipeline.net.shared.weight, torch.ones_like(head))

    def test_attention_segments(self):
        """A short packed sample cannot attend to any key in the following window."""
        import sys
        from benchmarks.training.adapters.cosmos_npu import attention

        def fake_attention(q, k, v, heads, layout, **kwargs):
            self.assertEqual((heads, layout), (2, "BSND"))
            self.assertIsNone(kwargs["atten_mask"])
            return (v.mean(1, keepdim=True).expand_as(q),)

        q = torch.zeros(1, 3, 2, 4)
        k = torch.zeros(1, 5, 2, 4)
        values = torch.arange(5.0).reshape(1, 5, 1, 1).expand_as(k)
        with patch.dict(sys.modules, torch_npu=SimpleNamespace(npu_fusion_attention=fake_attention)):
            result = attention(q, k, values, cumulative_seqlen_Q=torch.tensor([0, 1, 3]),
                               cumulative_seqlen_KV=torch.tensor([0, 2, 5]))
            torch.testing.assert_close(result[0, :, 0, 0], torch.tensor([0.5, 3., 3.]))
            with self.assertRaisesRegex(ValueError, "boundaries"):
                attention(q, k, values, cumulative_seqlen_Q=torch.tensor([0, 1, 2]),
                          cumulative_seqlen_KV=torch.tensor([0, 2, 5]))
            with self.assertRaisesRegex(ValueError, "single-sample"):
                attention(q, k, values, is_causal=True)

    def test_identical_ranks_do_not_pass_the_gate(self):
        """Equal training loss across workers cannot establish that each read its own data."""
        from benchmarks.training.cosmos3_nano import _check_distinct

        def duplicate(values, digest):
            values[:] = [digest, digest]

        def distinct(values, digest):
            values[:] = [digest, "different"]

        inputs = dict(video="camera", action="joint")
        with patch("torch.distributed.get_world_size", return_value=2):
            with patch("torch.distributed.all_gather_object", side_effect=duplicate):
                with self.assertRaisesRegex(ValueError, "Repeated"):
                    _check_distinct(inputs)
            with patch("torch.distributed.all_gather_object", side_effect=distinct):
                _check_distinct(inputs)
