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

import json
import tempfile
import unittest
from contextlib import nullcontext
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from benchmarks.training.accuracy import compare_native_step
from benchmarks.training.native_trace import world_trace


@unittest.skipUnless(find_spec("einops"), "Fast-WAM uses einops")
class FastWAMTest(unittest.TestCase):
    """Exercise the joint mask across two layers, including indirect information paths."""

    @staticmethod
    def _config():
        class Config(dict):
            __getattr__ = dict.__getitem__

        common = dict(num_heads=2, attn_head_dim=12, num_layers=2, text_dim=8, freq_dim=8, eps=1e-6, ffn_dim=32)
        video = Config(**common, patch_size=[1, 2, 2], in_dim=2, out_dim=2, hidden_dim=24)
        action = Config(**common, action_dim=7, hidden_dim=12)
        schedule = SimpleNamespace(train_shift=5., num_train_timesteps=1000)
        return SimpleNamespace(video_dit_config=video, action_dit_config=action, proprio_dim=8,
                               video_scheduler=schedule, action_scheduler=schedule)

    def test_frozen_vae_names(self):
        """Fail if any frozen VAE tensor has no source or shares its key with another tensor."""
        from benchmarks.training.evidence import frozen_parameters

        net = torch.nn.Module()
        net.vae = torch.nn.Linear(2, 1).requires_grad_(False)
        net.vae_names = {"weight": "conv.weight", "bias": "conv.bias"}
        self.assertEqual(frozen_parameters(net), {"vae.model.conv.weight": net.vae.weight,
                                                   "vae.model.conv.bias": net.vae.bias})
        net.vae_names["bias"] = "conv.weight"
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            frozen_parameters(net)
        del net.vae_names["bias"]
        with self.assertRaises(KeyError):
            frozen_parameters(net)

    def test_joint_training(self):
        from embodied.models.fastwam.dit import Mixture

        net = Mixture(self._config(), "cpu")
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

    @unittest.skipUnless(find_spec("transformers"), "Fast-WAM uses a local UMT5 tokenizer")
    def test_detached_action_is_detected(self):
        """Identical scalar losses must not conceal a disconnected action head."""
        from embodied.models.fastwam.policy import FastWAM

        plan = dict(model="fastwam", measurement=dict(updates=1), hardware=dict(device="cpu"), seed=42)

        def run(root, role, disconnect):
            torch.manual_seed(17)
            model = FastWAM(self._config(), torch.device("cpu")).to_empty(device="cpu")
            for param in model.parameters():
                torch.nn.init.normal_(param, std=0.1)
            self.assertEqual({k.split(".")[0] for k in model.state_dict()}, {"mot", "proprio_encoder"})
            sample = dict(latents=torch.randn(1, 2, 3, 4, 4), video=torch.randn(1, 3, 9, 4, 4),
                          context=torch.randn(1, 3, 8), context_mask=torch.ones(1, 3, dtype=torch.bool),
                          proprio=torch.randn(1, 1, 8), action=torch.randn(1, 4, 7),
                          action_is_pad=torch.tensor([[False, False, False, True]]),
                          image_is_pad=torch.zeros(1, 9, dtype=torch.bool))
            optimizer = torch.optim.AdamW(model.parameters())
            scheduler = model.train_action_scheduler
            action_loss = scheduler.loss

            def update():
                detach = patch.object(scheduler, "loss", lambda *args: action_loss(*args).detach())
                with detach if disconnect else nullcontext():
                    loss, metrics = model(sample)
                self.assertTrue(loss.requires_grad)
                self.assertFalse(any(x.requires_grad for x in metrics.values()))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                return dict(source_windows=[dict(episode=1, frame=0)])

            trainer = SimpleNamespace(model=model, recipe=SimpleNamespace(policy=model),
                                      optimizer=optimizer, update=update)
            folder = Path(root) / role
            folder.mkdir()
            world_trace(trainer, plan, folder)
            return json.loads((folder / "trace-0.jsonl").read_text())

        with tempfile.TemporaryDirectory() as root:
            left = run(root, "reference", False)
            right = run(root, "candidate", True)
        for key in ("loss", "loss_video", "loss_action"):
            self.assertEqual(left["metrics"][key], right["metrics"][key])
        self.assertEqual(len(left["pre_clip"]), 3)
        self.assertTrue(all(v["norm"] > 0 for v in left["pre_clip"].values()))
        self.assertNotIn("mot.mixtures.action.head.weight", right["pre_clip"])
        report = dict(observations=[], differences=[])
        with self.assertRaisesRegex(ValueError, "optimized parameter counts"):
            compare_native_step(plan, 1, left, right, report, {}, {}, 0, 0)
        self.assertIn("pre_clip", [item["field"] for item in report["differences"]])
