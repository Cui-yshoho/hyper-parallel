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

"""DROID training contracts exercised without an NVIDIA training installation."""

import copy
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from benchmarks.training.cosmos3_nano import _launch
from benchmarks.training.panel import _check_nano_step
from embodied.config import load_config
from embodied.models.cosmos3_nano.droid import Droid, noise, prompt
from embodied.models.cosmos3_nano.model import DroidAdamW, Recipe, parameter_groups
from embodied.models.cosmos3_nano.network import Nano, flow_loss, patchify, positions, unpatchify
from embodied.models.registry import get_model


class TestDroid(unittest.TestCase):
    def test_recipe_and_trainable_keys(self):
        self.assertIs(get_model("cosmos3_nano"), Recipe)
        with torch.device("meta"):
            model = Nano()
        main, actions = parameter_groups(model)
        self.assertEqual([len(group["params"]) for group in (main, actions)], [405, 5])
        self.assertEqual(len(model.state_dict()), 807)
        self.assertFalse(model.language_model.model.embed_tokens.weight.requires_grad)
        self.assertTrue(model.language_model.model.layers[0].self_attn.k_proj_moe_gen.weight.requires_grad)
        for change in ("training.shuffle=true", "training.accumulation=2", "training.micro_batch=2",
                       "distributed.backend=hyper", "training.steps=100001", "loader.async_h2d=true"):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "DROID"):
                load_config("cosmos3_nano", [change])

    def test_windows_resume_at_the_same_frame(self):
        episodes = [dict(dataset_from_index=i * 1000, length=34 + i % 2) for i in range(27)]
        episodes[21]["length"] = 1  # The pinned 27-episode DROID slice has one incomplete demonstration.
        data = SimpleNamespace(meta=SimpleNamespace(episodes=episodes))
        with patch("embodied.models.cosmos3_nano.droid.build_reader", return_value=data), \
                patch("transformers.AutoTokenizer.from_pretrained", return_value=None):
            ranks = [Droid(Path("."), Path("."), 12, i, 8, 42) for i in range(8)]
            self.assertEqual([d.windows[0] // 1000 for d in ranks], [18, 12, 25, 22, 16, 0, 5, 11])
            for rank, d in enumerate(ranks):
                short = Droid(Path("."), Path("."), 5, rank, 8, 42)
                self.assertEqual(d.windows[:5], short.windows)
                self.assertEqual(d.windows[1], d.windows[0] + 1)
                with self.assertRaises(IndexError):
                    d[(rank + 1) % 8]

    def test_patches_and_positions(self):
        x = torch.arange(48 * 9 * 4 * 6).view(48, 9, 4, 6)
        self.assertTrue(torch.equal(x, unpatchify(patchify(x), 4, 6)))
        p = positions(155, "cpu")
        self.assertEqual(p.shape, (3, 3248))
        self.assertEqual(p[:, 155].tolist(), [15155, 0, 0])
        self.assertEqual(p[:, 494].tolist(), [15155, 16, 19])
        self.assertTrue(torch.equal(p[0, 155:-33:340], p[0, -33::4]))
        self.assertIn("33 out of 33.", prompt("pick", torch.zeros(33, 64)))

    def test_conditioning_and_noise(self):
        v = torch.ones(48, 9, 3, 4)
        a = torch.randn(33, 64)
        state = torch.get_rng_state()
        result = noise(v, a, 7, 1)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        video, actions = result[:2]
        self.assertTrue(torch.equal(video[:, 0], v[:, 0]))
        self.assertTrue(torch.equal(actions[0, :8], a[0, :8].bfloat16()))
        self.assertFalse(actions[:, 8:].any())
        for x, y in zip(result, noise(v, a, 7, 1)):
            self.assertTrue(torch.equal(x, y))
        self.assertFalse(torch.equal(video, noise(v, a, 7, 2)[0]))
        self.assertFalse(torch.equal(video, noise(v, a, 8, 1)[0]))

    def test_loss_excludes_padded_actions(self):
        prediction = torch.zeros(32, 64, requires_grad=True)
        target = torch.ones(33, 64)
        target[0] = 100
        target[:, 8:] = 100
        loss = flow_loss(prediction, target, 8)
        self.assertAlmostEqual(loss.item(), 32 / 33)
        loss.backward()
        self.assertFalse(prediction.grad[:, 8:].any())
        self.assertTrue(prediction.grad[:, :8].ne(0).all())

    def test_adam_resume(self):
        def build():
            model = torch.nn.Module()
            model.shared = torch.nn.Parameter(torch.ones(4))
            model.action_modality_embed = torch.nn.Parameter(torch.ones(4))
            return model, DroidAdamW(parameter_groups(model), weight_decay=.05, betas=(.9, .99))

        model, opt = build()
        for p in model.parameters():
            p.grad = torch.ones_like(p)
        opt.step()
        clone, saved = build()
        clone.load_state_dict(model.state_dict())
        saved.load_state_dict(copy.deepcopy(opt.state_dict()))
        for current, optimizer in ((model, opt), (clone, saved)):
            for param in current.parameters():
                param.grad = torch.full_like(param, -.25)
            optimizer.step()
            self.assertEqual(optimizer.param_groups[0]["updates"], 2)
            self.assertAlmostEqual(optimizer.param_groups[1]["lr"], .001 * .4 * 99998 / 100000)
        for left, right in zip(model.parameters(), clone.parameters()):
            self.assertTrue(torch.equal(left, right))
            self.assertTrue(torch.equal(opt.state[left]["ema"], saved.state[right]["ema"]))

    def test_only_candidate_loses_the_reference_pythonpath(self):
        env = dict.fromkeys(("COSMOS_CKPT", "BASE_CHECKPOINT_PATH", "WAN_VAE_PATH", "DROID_ROOT"), "assets")
        env["PYTHONPATH"] = "upstream"
        with TemporaryDirectory() as folder, patch.dict(os.environ, env), \
                patch("benchmarks.training.cosmos3_nano.subprocess.run") as run, \
                patch.object(Path, "read_text", return_value="{}"):
            for name in ("cosmos_step", "worldtrainer"):
                _launch(Path(folder), name, True, 0, 2, Path("venv/bin/python"))
            reference, candidate = run.call_args_list
            self.assertEqual(reference.kwargs["env"]["PYTHONPATH"], "upstream")
            self.assertIsNone(reference.kwargs["cwd"])
            self.assertNotIn("--independent-worker", reference.args[0])
            self.assertNotIn("upstream", candidate.kwargs["env"]["PYTHONPATH"])
            self.assertEqual(candidate.kwargs["cwd"], Path(__file__).resolve().parents[2])
            self.assertIn("--independent-worker", candidate.args[0])
            self.assertTrue(Path(candidate.kwargs["env"]["DROID_ROOT"]).is_absolute())

    def test_incomplete_probe_cannot_be_published(self):
        def tensor(*shape):
            return dict(shape=list(shape), dtype="torch.float32", sha256="a" * 64)

        evidence = dict(inputs=dict(video=[[tensor(3, 33, 544, 736)]], action=[[tensor(33, 64)]],
                                    text_token_ids=[[tensor(155)]]),
                        metrics=dict(loss=1., loss_action=.05, loss_video=.05, grad_norm=1.),
                        probes={k: dict.fromkeys(("weight", "grad", "first", "second"), tensor(16))
                                for k in range(410)})
        _check_nano_step(evidence)
        del evidence["probes"][5]["second"]
        with self.assertRaisesRegex(ValueError, "Incomplete DROID"):
            _check_nano_step(evidence)
