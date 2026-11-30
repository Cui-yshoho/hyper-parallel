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
"""Test native model placement and FSDP policy wiring without a process group."""

from contextlib import ExitStack
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace
from pathlib import Path

import yaml

import torch
from torch import nn

from hyper_parallel.distributed.mesh import DistributedSetup, MeshContext
from hyper_parallel.models import embodied
from hyper_parallel.models.build_options import FSDP2Config
from hyper_parallel.trainer.config.target import Target
from hyper_parallel.trainer.config.parser import load_training_config
from hyper_parallel.trainer.config.resolver import import_target


class TestEmbodiedModelBuild(unittest.TestCase):
    """Verify shared model construction for distributed and single-rank callers."""

    def setUp(self) -> None:
        """Mock mesh, device and FSDP construction for CPU verification."""
        patches = ExitStack()
        self.addCleanup(patches.close)
        self.dist = patches.enter_context(patch.object(embodied, "dist"))
        self.dist.is_initialized.return_value = True
        self.dist.get_world_size.return_value = 2
        patches.enter_context(patch.object(embodied, "get_device_type", return_value="cpu"))
        self.manager = patches.enter_context(patch.object(embodied, "FSDP2Manager"))
        self.setup = DistributedSetup(
            mesh_context=MeshContext(dp_size=2, dp_shard_size=2),
            strategy_config=FSDP2Config(dp_shard_size=2, wrapper_class=["Linear"]),
        )

    def test_shared_placement_with_configured_child_units(self) -> None:
        """Apply ordinary FSDP selection using the Trainer strategy."""
        model = nn.Linear(2, 2).eval()
        loader = Mock(return_value=model)

        result = embodied.build_data_parallel_model(loader, self.setup)

        self.assertIs(result, model)
        self.assertTrue(model.training)
        loader.assert_called_once_with(torch.device("cpu"))
        self.manager.assert_called_once_with(
            config=self.setup.strategy_config, mesh_context=self.setup.mesh_context, fp32_main_params=False,
        )
        self.manager.return_value.parallelize.assert_called_once_with(model, ignored_params=None, root_only=False)

    def test_root_sharding_keeps_native_mode_and_frozen_parameters(self) -> None:
        """Keep native setup and pass only frozen weights to FSDP's exclusion set."""
        model = nn.Linear(2, 2).eval()
        model.bias.requires_grad_(False)
        self.setup.fp32_main_params = True

        embodied.build_data_parallel_model(
            Mock(return_value=model), self.setup, place_model=False, root_only=True, ignore_frozen_params=True,
        )

        self.assertFalse(model.training)
        self.assertTrue(self.manager.call_args.kwargs["fp32_main_params"])
        self.manager.return_value.parallelize.assert_called_once_with(
            model, ignored_params={model.bias}, root_only=True,
        )

    def test_one_rank_does_not_construct_fsdp(self) -> None:
        """Build and place a native policy directly for a one-rank job."""
        self.dist.get_world_size.return_value = 1
        setup = DistributedSetup(mesh_context=MeshContext(dp_size=1, dp_shard_size=1))
        model = nn.Linear(2, 2)

        self.assertIs(embodied.build_data_parallel_model(Mock(return_value=model), setup), model)
        self.manager.assert_not_called()

    def test_invalid_topology_is_rejected_before_loading(self) -> None:
        """Fail before loading checkpoint tensors on an incompatible mesh."""
        loader = Mock()
        setup = DistributedSetup(mesh_context=MeshContext(dp_size=2, dp_shard_size=1))

        with self.assertRaisesRegex(ValueError, "pure data-parallel mesh"):
            embodied.build_data_parallel_model(loader, setup)

        loader.assert_not_called()
        self.manager.assert_not_called()

    def test_configured_loader_receives_device_after_validation(self) -> None:
        """Reject unsupported dtype or topology before invoking the YAML loader."""
        loader = Mock(return_value=nn.Linear(2, 2))
        target = Target(
            embodied.build_embodied_model, target_path="hyper_parallel.models.embodied.build_embodied_model",
            loader=Target(loader, target_path="native_loader", checkpoint="weights"),
            required_init_dtype="float32",
        )
        invalid_setup = DistributedSetup(mesh_context=MeshContext(dp_size=2, dp_shard_size=1))
        with self.assertRaisesRegex(ValueError, "requires model_init_dtype=float32"):
            target.build(distributed_setup=self.setup, model_init_dtype="bfloat16")
        with self.assertRaisesRegex(ValueError, "pure data-parallel mesh"):
            target.build(distributed_setup=invalid_setup, model_init_dtype="float32")
        loader.assert_not_called()

        self.assertIs(target.build(distributed_setup=self.setup, model_init_dtype="float32"), loader.return_value)
        loader.assert_called_once_with(checkpoint="weights", device=torch.device("cpu"), dtype="float32")


class TestModelMaterialization(unittest.TestCase):
    """Verify construction ordering and failure boundaries for all native model sources."""

    def test_stages_execute_in_order_and_preserve_rng(self) -> None:
        """Keep weights and preparation on the unwrapped model before creating the Trainer adapter."""
        events = []
        model = nn.Linear(2, 2)

        def factory(device: torch.device, dtype: torch.dtype) -> tuple:
            """Record construction and consume constructor RNG."""
            events.append(("factory", device, dtype))
            torch.rand(2)
            return model, {"width": 2}

        def weights(model: nn.Module) -> None:
            """Record the model receiving external weights."""
            events.append(("weights", model))

        def prepare(model: nn.Module, config: dict, device: torch.device, dtype: torch.dtype) -> None:
            """Record preparation context before forward adaptation."""
            events.append(("prepare", model, config, device, dtype))

        def adapter(policy: nn.Module, config: object) -> nn.Module:
            """Record the final model and serialized configuration."""
            events.append(("adapter", policy, config.native_model))
            return policy

        target = Target(embodied.materialize_model, target_path="hyper_parallel.models.embodied.materialize_model",
                        factory=Target(factory, target_path="tests.factory"), model_path="0", config_path="1",
                        weights=Target(weights, target_path="tests.weights"),
                        preparation=Target(prepare, target_path="tests.prepare"),
                        adapter=Target(adapter, target_path="tests.adapter"))
        rng = torch.get_rng_state()
        self.assertIs(target.build(device=torch.device("cpu")), model)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual([event[0] for event in events], ["factory", "weights", "prepare", "adapter"])
        self.assertIs(events[1][1], model)
        self.assertIs(events[2][1], model)
        self.assertIs(events[3][1], model)
        self.assertEqual(events[0][2], torch.float32)
        self.assertEqual(events[3][2], {"width": 2})

    def test_failed_weights_stop_before_preparation_and_restore_rng(self) -> None:
        """A restore failure leaves later phases uncalled and preserves the caller RNG."""
        def factory() -> nn.Module:
            """Allocate a configured module using the caller RNG."""
            model = nn.Linear(2, 2)
            model.config = {}
            return model

        weights = Mock(side_effect=RuntimeError("incompatible weights"))
        preparation = Mock()
        adapter = Mock()
        rng = torch.get_rng_state()
        with self.assertRaisesRegex(RuntimeError, "incompatible weights"):
            embodied.materialize_model(
                Target(factory, target_path="tests.factory"), torch.device("cpu"),
                weights=Target(weights, target_path="tests.weights"),
                preparation=Target(preparation, target_path="tests.prepare"),
                adapter=Target(adapter, target_path="tests.adapter"),
            )
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        preparation.assert_not_called()
        adapter.assert_not_called()

    def test_invalid_dtype_is_rejected_before_construction(self) -> None:
        """Reject integer and unknown dtypes before importing or allocating a model."""
        factory = Mock()
        for dtype in ("int64", "missing_dtype"):
            with self.subTest(dtype=dtype), self.assertRaisesRegex(ValueError, "floating point model dtype"):
                embodied.materialize_model(Target(factory, target_path="tests.factory"),
                                         torch.device("cpu"), dtype=dtype)
        factory.assert_not_called()

    def test_initialization_validates_all_bindings_before_running_methods(self) -> None:
        """A missing configured lifecycle method fails before changing model placement or mode."""
        model = nn.Linear(2, 2)
        model.train = Mock()
        with self.assertRaises(AttributeError):
            embodied.initialize_model(model, {}, torch.device("cpu"), torch.float32,
                                    [{"method": "train"}, {"method": "missing_method"}])
        model.train.assert_not_called()

    def test_factory_result_selection_supports_nested_namespaces(self) -> None:
        """Select native tuples, attributes and mappings with the same dotted path contract."""
        value = (None, SimpleNamespace(model={"width": 3}))
        self.assertEqual(embodied.select_model_value(value, "1.model.width"), 3)
        self.assertIs(embodied.select_model_value(value, ""), value)

    def test_all_recipes_share_materialization_and_preserve_model_namespaces(self) -> None:
        """Check resolved recipe construction without allocating any native model weights."""
        def native_target(**kwargs: object) -> None:
            """Stand in for optional upstream functions during config validation."""

        def resolve_target(path: str, **kwargs: object) -> object:
            """Resolve public components while keeping optional libraries outside this unit test."""
            if path.startswith(("openwam.", "lerobot.")):
                return native_target
            return import_target(path, **kwargs)

        root = Path(__file__).resolve().parents[3] / "hyper_parallel/models"
        recipes = list(root.glob("*/recipes/libero_spatial.yaml"))
        recipes = [path for path in recipes if path.parent.parent.name in ("pi05", "fastwam", "groot_n17")]
        recipes.append(root / "openwam_alpha/recipes/libero.yaml")
        self.assertEqual(len(recipes), 4)
        with patch("hyper_parallel.trainer.config.resolver.import_target", side_effect=resolve_target):
            for recipe in recipes:
                with self.subTest(recipe=recipe):
                    config = load_training_config(recipe)
                    self.assertIs(config.model.callable, embodied.build_embodied_model)
                    self.assertIs(config.model.loader.callable, embodied.materialize_model)
                    adapter = config.model.loader.adapter
                    self.assertIsNotNone(adapter)
                    raw = yaml.safe_load(recipe.read_text())
                    self.assertNotIn("runtime_options", raw["model"]["loader"])
