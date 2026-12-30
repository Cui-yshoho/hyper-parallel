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

"""CPU checks for OpenWAM joint training without the reference framework."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace

import torch


@unittest.skipUnless(find_spec("einops") and find_spec("transformers"), "Wan components required")
class AlphaTest(unittest.TestCase):
    def test_compensated_rotary(self):
        """Check nonuniform frequencies, both directions and multiple heads against complex rotation."""
        from embodied.models.wan.dit import frequencies, rotate
        from embodied.models.wan.rotary import split_frequencies

        generator = torch.Generator().manual_seed(123)
        for tokens in (1, 32, 123):
            freqs = frequencies(128)[:tokens, None]
            table = split_frequencies(freqs, torch.device("cpu"))
            x = torch.randn(2, tokens, 384, dtype=torch.bfloat16, generator=generator, requires_grad=True)
            grad = torch.randn(x.shape, dtype=x.dtype, generator=generator)
            expected, actual = (rotate(x, t, 3) for t in (freqs, table))
            self.assertTrue(torch.equal(expected, actual))
            reference, = torch.autograd.grad(expected, x, grad)
            result, = torch.autograd.grad(actual, x, grad)
            self.assertTrue(torch.equal(reference, result))

    def test_masked_flow_weights(self):
        """Check the clean frame, masked elements, modality weights and video-only path."""
        from embodied.models.openwam_alpha.flow import JointWAM

        def corrupt(x):
            return x.clone(), torch.zeros_like(x), torch.ones(1), torch.tensor([2.])

        class Predictor(torch.nn.Module):
            video_scheduler = action_scheduler = SimpleNamespace(corrupt=corrupt)

            def forward(self, video, action, t, u):
                return video, action

        inputs = dict(input_latents=torch.tensor([0., 2., 99.]).view(1, 1, 3, 1, 1),
                      first_frame_latents=torch.full((1, 1, 1, 1, 1), 9.),
                      actions=torch.tensor([[[3., 99.]]]), action_is_pad=torch.tensor([[[False, True]]]),
                      video_is_pad=torch.tensor([[False, True]]))
        net = Predictor()
        loss, parts = JointWAM(net, dict(video_weight=3., action_weight=5.))(inputs)
        self.assertEqual(loss.item(), 114.)
        self.assertEqual(parts["loss_video"].item(), 24.)
        self.assertEqual(parts["loss_action"].item(), 90.)
        net.action_scheduler = None
        loss, parts = JointWAM(net, dict(video_weight=3., action_weight=0.))(inputs)
        self.assertEqual(loss.item(), 24.)
        self.assertEqual(parts["loss_action"].item(), 0.)

    def test_mutual_attention(self):
        from embodied.models.openwam_alpha.alpha import ActionExpert, mutual_mask
        from embodied.models.wan.dit import Expert, frequencies, joint_forward

        shared = dict(num_heads=2, attn_head_dim=12, num_layers=2, text_dim=8, freq_dim=8, eps=1e-6, ffn_dim=32)
        video = Expert(SimpleNamespace(**shared, patch_size=(1, 2, 2), in_dim=2, out_dim=2, hidden_dim=24), True)
        action = ActionExpert(SimpleNamespace(**shared, action_dim=7, hidden_dim=12))
        rng = torch.Generator().manual_seed(42)
        for module in (video, action):
            for p in module.parameters():
                torch.nn.init.normal_(p, std=0.2, generator=rng)
        pixels = torch.randn(2, 2, 3, 4, 4, generator=rng)
        actions = torch.randn(2, 4, 7, generator=rng)
        context = torch.randn(2, 3, 8, generator=rng)
        step = torch.tensor([1., 2.])

        def predict(a):
            return joint_forward(video, action, (frequencies(4),) * 3, frequencies(12), mutual_mask, pixels, a,
                                 step, step, context, torch.ones(2, 3, dtype=torch.bool), recompute=True)

        v, a = predict(actions)
        with torch.no_grad():
            other, _ = predict(-actions)
            self.assertTrue(torch.equal(v[:, :, 0], other[:, :, 0]))
            self.assertFalse(torch.equal(v[:, :, 1:], other[:, :, 1:]))
        (v.square().mean() + a.square().mean()).backward()
        self.assertTrue(all(p.grad is not None for p in action.parameters()))
        action.zero_grad(set_to_none=True)
        only, absent = predict(None)
        self.assertIsNone(absent)
        only.mean().backward()
        self.assertTrue(all(p.grad is None for p in action.parameters()))

    def test_bf16_action_gradient(self):
        from embodied.models.openwam_alpha.alpha import ActionNorm

        norm = ActionNorm(32, 1e-6).bfloat16()
        torch.nn.init.ones_(norm.weight)
        x = torch.randn(4, 32, generator=torch.Generator().manual_seed(7), dtype=torch.bfloat16, requires_grad=True)
        reference = (x.float() * (x.float().square().mean(-1, keepdim=True) + 1e-6).rsqrt()).bfloat16()
        grad = torch.autograd.grad(norm(x).sum(), x)[0]
        self.assertTrue(torch.equal(grad, torch.autograd.grad(reference.sum(), x)[0]))


@unittest.skipUnless(find_spec("einops") and find_spec("transformers"), "Cosmos3 components required")
class EdgeTest(unittest.TestCase):
    def test_read_only_state_and_padding(self):
        from embodied.models.cosmos3_edge.backbone import joint_mask

        valid = torch.tensor([[True, False], [True, True]])
        mask = joint_mask(torch.empty(2, 7, 4), 2, valid, 2)[:, 0]
        self.assertFalse(mask[0, :, 1].any())
        self.assertTrue(mask[1, :, :2].all())
        self.assertTrue(mask[:, :, -1].all())
        self.assertFalse(mask[:, -1, 2:-1].any())
        self.assertFalse(mask[:, :2, 4:-1].any())
        self.assertTrue(mask[:, 2:-1, 2:].all())

    def test_generation_and_vae_precision(self):
        from embodied.models.cosmos3_edge.backbone import Action, WanNorm

        action = Action(16)
        tokens = action.input_proj(torch.randn(2, 3, 80), torch.tensor([1., 2.]))
        self.assertEqual(action.decode(tokens).shape, (2, 3, 80))
        x = torch.randn(3, 16, 4, 4, generator=torch.Generator().manual_seed(0)).bfloat16()
        norm = WanNorm(SimpleNamespace(gamma=torch.ones(16, 1, 1).bfloat16(), bias=0., channel_first=True, scale=4.))
        expected = torch.nn.functional.normalize(x, dim=1) * 4.
        self.assertTrue(torch.equal(norm(x), expected))
        self.assertFalse(torch.equal(norm(x), (torch.nn.functional.normalize(x.float(), dim=1) * 4.).bfloat16()))
