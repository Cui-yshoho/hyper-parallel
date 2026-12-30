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


"""Small CPU checks for the LIBERO architecture without FastWAM or its weights."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace

import torch


@unittest.skipUnless(find_spec("einops"), "Fast-WAM uses einops")
class FastWAMTest(unittest.TestCase):
    """Exercise the joint mask across two layers, including indirect information paths."""

    def test_joint_training(self):
        from embodied.models.fastwam.dit import Mixture

        class Config(dict):
            __getattr__ = dict.__getitem__

        common = dict(num_heads=2, attn_head_dim=12, num_layers=2, text_dim=8, freq_dim=8, eps=1e-6, ffn_dim=32)
        video = Config(**common, patch_size=[1, 2, 2], in_dim=2, out_dim=2, hidden_dim=24)
        action = Config(**common, action_dim=7, hidden_dim=12)
        cfg = SimpleNamespace(video_dit_config=video, action_dit_config=action)
        net = Mixture(cfg, "cpu")
        net.mixtures.to_empty(device="cpu")
        rng = torch.Generator().manual_seed(42)
        for param in net.parameters():
            torch.nn.init.normal_(param, std=0.1, generator=rng)
        frames = torch.randn(2, 2, 3, 4, 4, generator=rng)
        actions = torch.randn(2, 4, 7, generator=rng)
        cond = (torch.tensor([1., 2.]), torch.tensor([3., 4.]), torch.randn(2, 3, 8, generator=rng),
                torch.ones(2, 3, dtype=torch.bool))
        v, a = net(frames, actions, *cond)
        self.assertEqual(v.shape, frames.shape)
        self.assertEqual(a.shape, actions.shape)
        other = frames.clone()
        other[:, :, 1:] *= -1
        with torch.no_grad():
            torch.testing.assert_close(net(other, actions, *cond)[1], a, rtol=0, atol=0)
            torch.testing.assert_close(net(frames, -actions, *cond)[0], v, rtol=0, atol=0)
        (v.square().mean() + a.square().mean()).backward()
        for name, param in net.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(torch.isfinite(param.grad).all(), name)

    @unittest.skipUnless(find_spec("transformers"), "Fast-WAM uses a local UMT5 tokenizer")
    def test_padding_reduction(self):
        from embodied.models.fastwam.policy import Flow

        schedule = Flow(SimpleNamespace(train_shift=5., num_train_timesteps=1000))
        errors = torch.tensor([[2., 8.], [3., 7.]], requires_grad=True)
        mask = torch.tensor([[False, True], [True, True]])
        t = torch.tensor([500., 500.])
        loss = schedule.loss(errors, mask, t)
        self.assertAlmostEqual(loss.item(), (1 - schedule.minimum) / schedule.scale, places=5)
        loss.backward()
        self.assertTrue((errors.grad[mask] == 0).all())
