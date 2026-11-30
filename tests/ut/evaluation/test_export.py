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
"""Test policy DCP exports and recipe reconstruction without full native model weights."""

import json
import sys
from contextlib import nullcontext
from importlib import import_module
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from hyper_parallel.core.distributed_checkpoint.api import save
from scripts.export_fastwam import export_fastwam


class TestFastWamExport(TestCase):
    """Restore native expert weights and publish a complete policy directory."""

    def test_export_restores_experts_and_statistics(self) -> None:
        """Use the training weights and leave frozen assets in their original package."""
        with TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root / "dcp"
            checkpoint.mkdir()
            original = torch.zeros(2, dtype=torch.bfloat16)
            trained = torch.ones_like(original)
            base_checkpoint = root / "base.pt"
            torch.save({"mot": {"weight": original}, "proprio_encoder": {"bias": original}}, base_checkpoint)
            with (
                patch("hyper_parallel.core.distributed_checkpoint.api.dist.get_rank", return_value=0),
                patch("hyper_parallel.core.distributed_checkpoint.api.dist.get_world_size", return_value=1),
                patch("hyper_parallel.core.distributed_checkpoint.api.dist.barrier"),
            ):
                save({"model": {
                    "policy.mot.weight": trained,
                    "policy.proprio_encoder.bias": trained * 2,
                    "policy.text_encoder.weight": original,
                }}, checkpoint_id=checkpoint, no_dist=True)
            # A one-rank fixture already contains all shards needed for a global export.
            (checkpoint / "0.metadata").rename(checkpoint / ".metadata")

            model_config, data_config, stats_file = [root / name for name in ("model.yaml", "data.yaml", "stats.json")]
            for path in (model_config, data_config, stats_file):
                path.write_text("{}", encoding="utf-8")
            output = root / "policy"
            export_fastwam(checkpoint, base_checkpoint, model_config, data_config, stats_file, output, 7)

            result = torch.load(output / "model.pt", map_location="cpu", weights_only=True)
            self.assertEqual(set(result), {"mot", "proprio_encoder", "step", "torch_dtype"})
            self.assertEqual(result["step"], 7)
            torch.testing.assert_close(result["mot"]["weight"], trained)
            torch.testing.assert_close(result["proprio_encoder"]["bias"], trained * 2)
            for name in ("model_config.yaml", "data_config.yaml", "dataset_stats.json"):
                self.assertEqual((output / name).read_text(encoding="utf-8"), "{}")


class TestRecipePolicyExport(TestCase):
    """Verify export reconstruction uses the same model component graph as training."""

    def test_pi05_export_uses_recipe_and_dcp_only_weights(self) -> None:
        """Construct with the recipe factory and defer complete parameter restoration to DCP."""
        # Export initialization is optional in environments without the native policy dependencies.
        with patch.dict(sys.modules, {"transformers.initialization": SimpleNamespace(no_init_weights=nullcontext)}):
            exporter = import_module("scripts.export_pi05")
            training = SimpleNamespace(model=SimpleNamespace(loader=Mock()))
            loader = training.model.loader
            config = loader.factory.config.build.return_value
            model = loader.replace.return_value.build.return_value
            processor, postprocessor = Mock(), Mock()
            reader = object()
            with TemporaryDirectory() as directory:
                root = Path(directory)
                output = root / "export"
                with patch.object(exporter, "load_training_config", return_value=training) as load_config, \
                        patch.object(exporter, "open_training_checkpoint", return_value=reader), \
                        patch.object(exporter, "restore_policy_model") as restore, \
                        patch.object(exporter, "build_policy_processors", return_value=(processor, postprocessor)):
                    exporter.export_pi05(root / "dcp", root / "base", root / "tokenizer", root / "stats", output)
                self.assertTrue(output.is_dir())
                self.assertEqual(load_config.call_args.args[0].name, "libero_spatial.yaml")
                overrides = dict(option.split("=", 1) for option in load_config.call_args.args[1])
                self.assertEqual(json.loads(overrides["--model.loader.factory.config.checkpoint"]), str(root / "base"))
            loader.factory.replace.assert_called_once_with(config=config)
            loader.replace.assert_called_once_with(factory=loader.factory.replace.return_value, weights=None)
            loader.replace.return_value.build.assert_called_once_with(device=torch.device("cpu"))
            restore.assert_called_once_with(reader, model)
            model.policy.model.paligemma_with_expert.paligemma.tie_weights.assert_called_once_with(recompute_mapping=False)
            model.policy.save_pretrained.assert_called_once()
            processor.save_pretrained.assert_called_once()
            postprocessor.save_pretrained.assert_called_once()

    def test_groot_export_uses_recipe_metadata_and_checkpoint_namespace(self) -> None:
        """Keep native metadata attached while restoring and publishing the recipe-built policy."""
        exporter = import_module("scripts.export_groot_n17")
        training = SimpleNamespace(model=SimpleNamespace(loader=Mock()))
        model = training.model.loader.build.return_value
        processor, postprocessor = Mock(), Mock()
        reader = object()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "export"
            with patch.object(exporter, "load_training_config", return_value=training) as load_config, \
                    patch.object(exporter, "open_training_checkpoint", return_value=reader), \
                    patch.object(exporter, "restore_policy_model") as restore, \
                    patch.object(exporter, "build_policy_processors", return_value=(processor, postprocessor)) as processors:
                exporter.main(["--training-checkpoint", str(root / "dcp"), "--checkpoint", str(root / "base"),
                               "--processor-dir", str(root / "processor"), "--dataset-root", str(root / "data"),
                               "--output-dir", str(output)])
            self.assertTrue(output.is_dir())
            self.assertEqual(load_config.call_args.args[0].name, "libero_spatial.yaml")
            overrides = dict(option.split("=", 1) for option in load_config.call_args.args[1])
            self.assertEqual(json.loads(overrides["--model.loader.factory.dataset_meta.dataset_root"]), str(root / "data"))
        training.model.loader.build.assert_called_once_with(device=torch.device("cpu"))
        restore.assert_called_once_with(reader, model)
        self.assertIs(processors.call_args.kwargs["dataset_meta"], model.policy.config._runtime_dataset_meta)
        model.policy.save_pretrained.assert_called_once()
