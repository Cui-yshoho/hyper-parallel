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


"""Explicit real-asset checks. Run from embodied/ with ASSET_ROOT and both upstream packages."""

import unittest
from pathlib import Path

import torch

from embodied.config import check_assets, load_config


class TestLiberoData(unittest.TestCase):
    """Compare native shapes, actual camera ordering and episode boundaries."""

    def test_fastwam_windows(self):
        from embodied.models.fastwam.model import rotary, settings
        from embodied.models.fastwam.processor import build_dataset, load_processor, prepare

        cfg = load_config("fastwam", [])
        check_assets(cfg)
        config = settings().data.train
        dataset = build_dataset(Path(cfg["data"]["path"]), config)
        processor = load_processor(config, Path(cfg["pretrained"]) / "libero_uncond_2cam224_dataset_stats.json")
        end = int(dataset.meta.episodes[0]["dataset_to_index"])
        for index in (0, end // 2, end - 14, end - 1):
            sample = dataset[index]
            actions = sample["action"].clone()
            result = prepare(sample, processor)
            self.assertEqual(result["video"].shape, (3, 9, 224, 448))
            self.assertEqual(result["action"].shape, (32, 7))
            self.assertEqual(result["proprio"].shape, (32, 8))
            self.assertEqual(int((~result["action_is_pad"]).sum()), min(end - index, 32))
            self.assertEqual(int((~result["image_is_pad"]).sum()), min((end - index + 3) // 4, 9))
            torch.testing.assert_close(actions, sample["action"])
            for i, camera in enumerate(("image", "wrist_image")):
                expected = sample["observation.images." + camera]
                for transform in processor.train_transforms:
                    expected = transform(expected)
                view = result["video"][..., i * 224:(i + 1) * 224]
                torch.testing.assert_close(view, expected.transpose(0, 1) * 2 - 1)
        tables = tuple(torch.randn(8, n, dtype=torch.complex64) for n in (4, 3, 3))
        expected = torch.stack([torch.cat([tables[0][i], tables[1][j], tables[2][k]])
                                for i in range(2) for j in range(3) for k in range(4)])
        torch.testing.assert_close(rotary(tables, 2, 3, 4), expected[:, None])

    def test_pi05_batch(self):
        from embodied.models.pi05.model import Recipe

        cfg = load_config("pi05", [])
        check_assets(cfg)
        recipe = Recipe(cfg, torch.device("cpu"))
        sample = recipe.dataset[0]
        batch, count = recipe.batch([sample])
        self.assertEqual(count, 50)
        self.assertEqual(batch["action"].shape, (1, 50, 7))
        torch.testing.assert_close(batch["observation.images.image2"][0], sample["observation.images.wrist_image"])
        gemma = recipe.model.policy.model.paligemma_with_expert
        self.assertFalse(any(p.requires_grad for p in gemma.paligemma.parameters()))
        self.assertTrue(any(p.requires_grad for p in gemma.gemma_expert.parameters()))
        self.assertFalse(gemma.gemma_expert.lm_head.weight.requires_grad)
