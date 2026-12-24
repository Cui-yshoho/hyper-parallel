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


"""Recipe validation is independent of the optional model installations."""

import tempfile
import unittest
from pathlib import Path

from embodied.config import check_assets, load_config


class TestLiberoRecipes(unittest.TestCase):
    """Require the full local checkpoints, processors and normalization metadata."""

    def check_recipe(self, name, option, files):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cfg = load_config(name, [f"pretrained={root}/policy", f"model_args.{option}={root}/aux",
                                     f"data.path={root}/data"])
            self.assertEqual(cfg["model"], name)
            self.assertEqual(cfg["training"]["micro_batch"], 1)
            for relative in files:
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            check_assets(cfg)
            for relative in files:
                path = root / relative
                path.unlink()
                with self.subTest(missing=relative), self.assertRaises(FileNotFoundError) as raised:
                    check_assets(cfg)
                self.assertIn(str(path), str(raised.exception))
                path.touch()

    def test_pi05(self):
        self.check_recipe("pi05", "tokenizer_path", [
            "policy/model.safetensors", "policy/config.json", "aux/tokenizer_config.json", "aux/tokenizer.json",
            "data/meta/info.json", "data/meta/pi05_stats.json",
        ])

    def test_fastwam(self):
        self.check_recipe("fastwam", "wan_path", [
            "policy/libero_uncond_2cam224.pt", "policy/libero_uncond_2cam224_dataset_stats.json",
            "aux/Wan2.2_VAE.pth", "aux/models_t5_umt5-xxl-enc-bf16.pth", "aux/google/umt5-xxl/tokenizer.json",
            "data/meta/info.json",
        ])

    def test_auxiliary_assets_are_model_specific(self):
        for name, wrong in (("pi05", "wan_path"), ("fastwam", "tokenizer_path")):
            with self.subTest(model=name), self.assertRaises(ValueError):
                load_config(name, [f"model_args.{wrong}=other"])
