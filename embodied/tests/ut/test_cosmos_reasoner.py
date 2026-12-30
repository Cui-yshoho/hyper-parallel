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

"""Check the independent VideoPhy-2 training contract without NVIDIA dependencies."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from embodied.checkpoint import descriptor_hashes
from embodied.config import check_assets, load_config
from embodied.distributed.backend import Backend
from embodied.models.cosmos3_reasoner_edge.data import VideoDialogs
from embodied.models.cosmos3_reasoner_edge.model import Reasoner, Recipe
from embodied.models.registry import get_model
from embodied.models.smoke import Recipe as Smoke
from embodied.trainer import WorldTrainer


class TestReasoner(unittest.TestCase):
    """Keep video-to-text SFT separate from video and action prediction."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.name = "cosmos3_reasoner_edge"

    def test_recipe(self):
        self.assertIs(get_model(self.name), Recipe)
        cfg = load_config(self.name, [])
        self.assertEqual(cfg["training"]["accumulation"], 8)
        self.assertEqual(cfg["model_args"]["lr"], 1e-6)
        for option in ("training.micro_batch=2", "model_args.lr=-1", "model_args.action_weight=1",
                       "model_args.schedule_steps=5", "training.steps=51"):
            with self.subTest(option=option), self.assertRaises(ValueError):
                load_config(self.name, [option])

    def test_snapshot_and_manifest(self):
        cfg = load_config(self.name, [f"pretrained={self.root}", f"data.path={self.root}"])
        for name in ("tokenizer.json", "tokenizer_config.json", "preprocessor_config.json",
                     "video_preprocessor_config.json", "chat_template.jinja", "meta.json"):
            (self.root / name).touch()
        (self.root / "config.json").write_text('{"model_type":"cosmos3_edge"}')
        weights = {"visual": "vision_encoder/model.safetensors", "lm_head.weight": "transformer/text.safetensors"}
        (self.root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weights}))
        with self.assertRaisesRegex(FileNotFoundError, "vision_encoder"):
            check_assets(cfg)
        for filename in weights.values():
            path = self.root / filename
            path.parent.mkdir()
            path.touch()
        check_assets(cfg)
        original = descriptor_hashes(cfg)
        (self.root / "meta.json").write_text("[]")
        self.assertNotEqual(original, descriptor_hashes(cfg))

    def test_dialog(self):
        row = {"conversation": "text.json", "media": "sample.mp4"}
        (self.root / "meta.json").write_text(json.dumps([row]))
        prompt = {"role": "user", "content": [{"type": "video", "video": "video_0"}]}
        answer = {"role": "assistant", "content": [{"type": "text", "text": "4"}]}
        path = self.root / "text.json"
        path.write_text(json.dumps({"conversations": [prompt]}))
        dataset = VideoDialogs(self.root)
        with self.assertRaisesRegex(ValueError, "Missing assistant"):
            dataset[0]
        path.write_text(json.dumps({"conversations": [prompt, answer]}))
        with patch("embodied.models.cosmos3_reasoner_edge.data.decode_video", return_value=([1, 2], 2.0)):
            item = dataset[0]["texts"]
        self.assertEqual(item[0]["content"][0]["video"], [1, 2])
        self.assertEqual(item[1], answer)

    def test_causal_count_and_freeze(self):
        recipe = Recipe.__new__(Recipe)
        recipe.processor = Mock()
        features = dict(input_ids=torch.arange(4), attention_mask=torch.ones(4), labels=torch.tensor([0, -100, 2, 3]),
                        video_grid_thw=torch.ones(1, 3), pixel_values_videos=torch.ones(8, 4))
        processor = Mock()
        processor.process.return_value = features
        with patch.dict("sys.modules", {"embodied.models.cosmos3_reasoner_edge.processor": processor}):
            data, count = recipe.host_batch([{}])
            self.assertEqual(count, 2)
            self.assertEqual(data["labels"].shape, (1, 4))
            self.assertEqual(data["video_grid_thw"].shape, (1, 3))
            features["labels"][1:] = -100
            with self.assertRaisesRegex(ValueError, "No supervised"):
                recipe.host_batch([{}])
        backbone = torch.nn.Module()
        backbone.visual = torch.nn.Linear(3, 4)
        backbone.projector = torch.nn.Linear(4, 2)
        recipe.lr = 1e-6
        group = recipe.optimizer(Reasoner(backbone)).param_groups[0]
        self.assertEqual(group["betas"], (0.9, 0.95))
        self.assertEqual(set(group["params"]), set(backbone.projector.parameters()))

    def test_independent_schedule(self):
        recipe = Recipe.__new__(Recipe)
        recipe.lr, recipe.horizon = 1e-6, 100
        for step, factor in ((0, 0.05), (1, 0.24), (5, 1.), (100, 0.1)):
            self.assertAlmostEqual(recipe.learning_rate(step) / recipe.lr, factor)

    def test_schedule_uses_completed_updates(self):
        cfg = load_config("smoke", ["training.accumulation=2"])
        backend = Backend(cfg["distributed"])
        recipe = Smoke(cfg, backend.device)
        recipe.learning_rate = Mock(return_value=2.4e-7)
        trainer = WorldTrainer(cfg, recipe, backend)
        trainer.step = 1
        row = trainer.update()
        recipe.learning_rate.assert_called_once_with(1)
        self.assertEqual(row["lr"], 2.4e-7)
        self.assertEqual(trainer.optimizer.param_groups[0]["lr"], row["lr"])


class TestStandaloneVideoQA(unittest.TestCase):
    """Preparation and source guards are available without model or NVIDIA packages."""

    def test_archive_to_dialog(self):
        from zipfile import ZipFile
        from benchmarks.training.prepare_videophy2 import prepare

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "videophy2_training.csv").write_text(
                "video_url,caption,pc\nhttps://example.org/a.mp4,first,3\nhttps://example.org/b.mp4,second,4\n"
            )
            with ZipFile(root / "videophy2_train.zip", "w") as archive:
                archive.writestr("videophy2_train/b.mp4", b"clip")
                archive.writestr("videophy2_train/a.mp4", b"other")
            prepare(root, root / "dialogs", 1, True)
            data = VideoDialogs(root / "dialogs")
            self.assertEqual(data.rows[0]["id"], "conversation_0002")
            dialog = json.loads((root / "dialogs" / data.rows[0]["conversation"]).read_text())["conversations"]
            self.assertEqual(dialog[0]["content"][0]["video"], "video_0")
            self.assertEqual(dialog[1]["content"][0]["text"], "4")

    def test_source_identity(self):
        from benchmarks.training.reasoner import source_info

        source = source_info("world")
        self.assertEqual(source["implementation"], "embodied")
        self.assertRegex(source["sha256"], "^[a-f0-9]{64}$")
