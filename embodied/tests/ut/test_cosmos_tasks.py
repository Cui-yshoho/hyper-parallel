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

"""Offline coverage of Cosmos3 video-only tasks and benchmark evidence."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from benchmarks.training.reasoner import SDK_DIFF, NVIDIA, digest
from benchmarks.training.reasoner_report import compare, read_run, report
from embodied.config import check_assets, load_config
from embodied.models.cosmos3_generator_edge.model import CaptionedVideos, Generator, flow_pair, generation_parameter
from embodied.models.cosmos3_reasoner_edge.model import Reasoner
from embodied.models.cosmos3_reasoner_nano.convert import source_key
from embodied.models.cosmos3_reasoner_nano.model import NanoReasoner
from embodied.models.registry import get_model


class TestCosmosTasks(unittest.TestCase):
    """Verify the task boundaries, trainable pathways and trajectory checks."""

    def test_distinct_tasks(self):
        for model in ("cosmos3_generator_edge", "cosmos3_reasoner_nano"):
            cfg = load_config(model, [])
            self.assertNotIn("action_weight", cfg["model_args"])
            self.assertNotIn("LIBERO", cfg["data"]["path"])
            self.assertIn("." + model + ".", get_model(model).__module__)
        for option in ("frames=1", "frames=6", "width=42", "height=-32", "lr=.nan", "action_weight=1"):
            with self.subTest(option=option), self.assertRaises(ValueError):
                load_config("cosmos3_generator_edge", ["model_args." + option])

    def test_nano_conversion_and_freeze(self):
        self.assertEqual(source_key("model.visual.pos_embed.weight"), "net.language_model.visual.pos_embed.weight")
        self.assertEqual(source_key("model.language_model.norm.weight"), "net.language_model.model.norm.weight")
        self.assertEqual(source_key("lm_head.weight"), "net.language_model.lm_head.weight")
        with self.assertRaises(ValueError):
            source_key("action2llm.weight")
        backbone = nn.Module()
        backbone.model = nn.Module()
        visual = nn.Module()
        backbone.model.visual = visual
        for key in ("patch_embed", "blocks", "pos_embed", "merger", "deepstack_merger_list"):
            setattr(visual, key, nn.Linear(2, 2))
        NanoReasoner(backbone)
        self.assertFalse(any(p.requires_grad for p in visual.blocks.parameters()))
        self.assertFalse(visual.pos_embed.weight.requires_grad)
        self.assertTrue(visual.merger.weight.requires_grad)
        self.assertTrue(visual.deepstack_merger_list.weight.requires_grad)

    def test_video_manifest_and_flow(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "metadata.jsonl").write_text(json.dumps({"video": "a.mp4", "caption": ""}))
            with self.assertRaisesRegex(ValueError, "caption"):
                CaptionedVideos(root, {})
            cfg = load_config("cosmos3_generator_edge", [f"pretrained={root}", f"data.path={root}"])
            with self.assertRaisesRegex(FileNotFoundError, "vae/config"):
                check_assets(cfg)
        clean, noise = torch.randn(1, 4, 3, 6, 8), torch.randn(1, 4, 3, 6, 8)
        sample, velocity = flow_pair(clean, noise, torch.tensor(0.4))
        torch.testing.assert_close(sample - 0.4 * velocity, clean)
        torch.testing.assert_close(sample + 0.6 * velocity, noise)

    def test_answer_gradients(self):
        """Only predictions immediately preceding valid answer tokens get supervision."""
        labels = torch.tensor([[-100, -100, 2, 4, -100]])
        for model in (Reasoner, NanoReasoner):
            logits = torch.randn(1, 5, 6, requires_grad=True)
            loss = model.answer_loss(logits, labels)
            expected = nn.functional.cross_entropy(logits[0, 1:3], labels[0, 2:4])
            torch.testing.assert_close(loss, expected)
            loss.backward()
            self.assertEqual(logits.grad.abs().sum(-1).ne(0).tolist(), [[False, True, True, False, False]])

    def test_video_gradient(self):
        """The velocity target reaches the generator and leaves the context stream frozen."""
        class Predictor(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj_in = nn.Linear(3, 3)
                self.context = nn.Linear(3, 3)

            def forward(self, noisy):
                return SimpleNamespace(sample=[self.proj_in(self.context(noisy))])

        net = Predictor()
        model = Generator(net)
        x, target = flow_pair(torch.zeros(2, 3), torch.ones(2, 3), torch.tensor(.25))
        loss, _ = model(dict(packed=dict(noisy=x), target=target))
        loss.backward()
        self.assertTrue(net.proj_in.weight.grad.isfinite().all())
        self.assertGreater(net.proj_in.bias.grad.abs().sum(), 0)
        self.assertIsNone(net.context.weight.grad)

    def test_video_parameters(self):
        for name in ("proj_in.weight", "layers.3.mlp_moe_gen.up_proj.weight", "layers.0.self_attn.add_q_proj.weight",
                     "layers.1.self_attn.k_norm_und_for_gen.weight", "norm_moe_gen.weight",
                     "time_embedder.linear_1.bias"):
            self.assertTrue(generation_parameter(name), name)
        for name in ("action_proj_in.weight", "layers.3.self_attn.to_q.weight", "embed_tokens.weight",
                     "layers.3.mlp.up_proj.weight", "audio_proj_in.weight"):
            self.assertFalse(generation_parameter(name), name)

    def test_reasoner_evidence(self):
        row = dict(step=1, sample="clip", tokens=4, supervised=2, lr=1e-6, loss=0.5, input_sha256="input",
                   grad_norm=1.0, grad_sha256="g", update_sha256="p")
        self.assertEqual(compare([row], [row]), [0.0])
        other = dict(row, loss=0.75)
        self.assertEqual(compare([row], [other], sdk=True), [0.25])
        with self.assertRaisesRegex(ValueError, "loss"):
            compare([row], [other])
        with self.assertRaisesRegex(ValueError, "input_sha256"):
            compare([row], [dict(row, input_sha256="changed")], sdk=True)
        with self.assertRaisesRegex(ValueError, "update_sha256"):
            compare([row], [dict(row, update_sha256="changed")])
        with self.assertRaises(ValueError):
            compare([row], [])
        with self.assertRaisesRegex(ValueError, "three separate"):
            report(Path("."), [Path(".")] * 3)
        self.assertNotEqual(digest({"ids": torch.tensor([2])}), digest({"ids": torch.tensor([3])}))

    def test_reject_incomplete_sdk_evidence(self):
        cfg = load_config("cosmos3_reasoner_edge", [
            "training.steps=60", "model_args.schedule_steps=60", "training.shuffle=false", "training.accumulation=1",
        ])
        manifest = dict(implementation="drivingsdk", source=dict(commit=NVIDIA, diff_sha256=SDK_DIFF),
                        config=cfg, warmup=10, deterministic=True, device="npu", torch_version="2.10",
                        assets={"meta.json": "a", "model.safetensors.index.json": "b"})
        rows = [dict(step=i + 1, sample=str(i), tokens=4, supervised=2, lr=1e-6, loss=1.0, seconds=1.0,
                     grad_norm=1.0, input_sha256="c" * 64, peak_mib=1) for i in range(60)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "manifest.json").write_text(json.dumps(manifest))
            metrics = root / "metrics.jsonl"
            metrics.write_text("\n".join(map(json.dumps, rows)))
            with self.assertRaisesRegex(ValueError, "learning rate"):
                read_run(root, "drivingsdk", 60)
            rows[0]["lr"] = 5e-8
            metrics.write_text("\n".join(map(json.dumps, rows)))
            torch.save({"grad": torch.ones(3200), "update": torch.zeros(3200)}, root / "1.pt")
            with self.assertRaisesRegex(ValueError, "Invalid update"):
                read_run(root, "drivingsdk", 60)
            with self.assertRaisesRegex(ValueError, "Invalid Reasoner run"):
                read_run(root, "nvidia", 60)
