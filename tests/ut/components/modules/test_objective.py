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
"""Native objective composition retains checkpoint ownership and optimizer order."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch
from omegaconf import OmegaConf
from torch import nn

from hyper_parallel.models.embodied import materialize_model, initialize_model
from hyper_parallel.components.losses.model_output import ModelOutputLoss
from hyper_parallel.components.modules.condition import (
    EncodedCondition, NativeConditionProvider, build_encoded_condition,
)
from hyper_parallel.components.modules.objective import ArchitectureTrainingModel
from hyper_parallel.components.optim.builders import build_native_optimizer
from hyper_parallel.trainer.config.target import Target
from hyper_parallel.trainer.dit_trainer import DiTTrainer


class ToyArchitecture(nn.Module):
    """Exercise the native architecture lifecycle with CPU-only parameters."""

    def __init__(self) -> None:
        super().__init__()
        self.video_backbone = nn.Module()
        self.video_backbone.text_encoder = nn.Linear(2, 2)
        self.video_backbone.vae = nn.Linear(2, 2)
        self.video_backbone.head = nn.Linear(2, 2)
        self.action_backbone = nn.Linear(2, 1)
        self.events = []

    def set_dtype_device(self, dtype: torch.dtype, device: torch.device) -> None:
        """Retain native placement behavior before freezing."""
        self.events.append("placement")
        self.to(device=device, dtype=dtype)

    def freeze_modules(self, names: list[str]) -> list[str]:
        """Freeze and select eval mode in the native lifecycle."""
        self.events.append("freeze")
        for name in names:
            self.get_submodule(name).requires_grad_(False).eval()
        return names

    def init_training_schedulers(self) -> None:
        """Record scheduler initialization order."""
        self.events.append("schedulers")

    def set_training_runtime(self, **options: bool) -> None:
        """Record runtime options passed to the upstream method."""
        self.events.append(options)

    def prepare_inputs(self, samples: list[dict]) -> dict:
        """Run frozen encoding before the trainable forward."""
        values = torch.stack([sample["values"] for sample in samples])
        return {"values": self.video_backbone.vae(self.video_backbone.text_encoder(values))}

    def compute_loss(self, values: torch.Tensor, lambda_video: float, lambda_action: float) -> dict:
        """Compute native weighted objectives and detached metric values."""
        video = self.video_backbone.head(values)
        action = self.action_backbone(video)
        video_loss = lambda_video * video.square().mean()
        action_loss = lambda_action * action.square().mean()
        return {"loss": video_loss + action_loss, "loss_video": video_loss.detach(),
                "loss_action": action_loss.detach()}


def native_groups(model: nn.Module) -> list[nn.Parameter]:
    """Retain the native action-before-video optimizer parameter order."""
    return [parameter for module in (model.architecture.action_backbone, model.architecture.video_backbone)
            for parameter in module.parameters() if parameter.requires_grad]


class TestArchitectureObjective(TestCase):
    """Validate deferred construction through the public loader and DiT entry point."""

    def _load(self) -> ArchitectureTrainingModel:
        config = OmegaConf.create({"model": {"freeze": ["video_backbone.text_encoder", "video_backbone.vae"]}})
        factory = Target(lambda: (None, ToyArchitecture(), config), target_path="tests.toy_architecture")
        preparation = Target(initialize_model, target_path="hyper_parallel.models.embodied.initialize_model", calls=[
            {"method": "set_dtype_device", "runtime_kwargs": {"dtype": "dtype", "device": "device"}},
            {"method": "train"},
            {"method": "freeze_modules", "config_kwargs": {"names": "freeze"}},
            {"method": "init_training_schedulers"},
            {"method": "set_training_runtime", "kwargs": {"use_gradient_checkpointing": True}},
        ])
        condition = Target(
            build_encoded_condition,
            target_path="hyper_parallel.components.modules.condition.build_encoded_condition",
            encode_method="architecture.prepare_inputs",
            encoder_paths=["architecture.video_backbone.text_encoder", "architecture.video_backbone.vae"],
            collate_fn="builtins.list",
        )
        optimizer = Target(
            build_native_optimizer, target_path="hyper_parallel.components.optim.builders.build_native_optimizer",
            parameter_groups=Target(native_groups, target_path="tests.native_groups"),
            optimizer=Target(torch.optim.AdamW, target_path="torch.optim.AdamW",
                             lr=1e-4, betas=(0.9, 0.95), foreach=False),
        )
        adapter = Target(
            ArchitectureTrainingModel,
            target_path="hyper_parallel.components.modules.objective.ArchitectureTrainingModel",
            objective_kwargs={"lambda_video": 0.5, "lambda_action": 2.0},
            metric_fields={"video_loss": "loss_video", "action_loss": "loss_action"},
            condition=condition, optimizer=optimizer,
        )
        return Target(
            materialize_model, target_path="hyper_parallel.models.embodied.materialize_model",
            factory=factory, dtype="float32", model_path="1", config_path="2.model",
            preparation=preparation, adapter_model_arg="architecture", adapter=adapter,
        ).build(device=torch.device("cpu"))

    def test_lifecycle_rng_and_strict_checkpoint_restore(self) -> None:
        """Keep model construction RNG isolated and preserve the architecture checkpoint namespace."""
        rng = torch.get_rng_state()
        model = self._load()
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertEqual(model.architecture.events,
                         ["placement", "freeze", "schedulers", {"use_gradient_checkpointing": True}])
        state = {name: value.clone() for name, value in model.state_dict().items()}
        self.assertTrue(all(name.startswith("architecture.") for name in state))
        model.load_state_dict(state, strict=True)
        self.assertEqual(set(state), {f"architecture.{name}" for name in model.architecture.state_dict()})
        condition = NativeConditionProvider.build_condition_model(model=model, device=torch.device("cpu"))
        self.assertEqual(list(condition.parameters()), [])
        encoded = condition.get_condition(samples=[{"values": torch.ones(2, requires_grad=True)}])
        self.assertFalse(encoded["inputs"]["values"].requires_grad)
        output = model(**encoded)
        output.loss.backward()
        self.assertIsNotNone(model.architecture.action_backbone.weight.grad)
        self.assertIsNone(model.architecture.video_backbone.vae.weight.grad)
        self.assertTrue(all(not metric.requires_grad for metric in output.extra_metrics.values()))
        optimizer = model.build_optimizer()
        self.assertEqual([id(value) for value in optimizer.param_groups[0]["params"]],
                         [id(value) for value in native_groups(model)])
        self.assertEqual(optimizer.defaults["betas"], (0.9, 0.95))

    def test_dit_forward_backward_uses_configured_condition(self) -> None:
        """Exercise the actual Trainer micro-batch entry with native loss and frozen encoders."""
        model = self._load()
        trainer = object.__new__(DiTTrainer)
        trainer.base = SimpleNamespace(
            model=model, condition_model=NativeConditionProvider.build_condition_model(
                model=model, device=torch.device("cpu")),
            loss_fn=ModelOutputLoss(), num_micro_batches=1, model_fwd_context=nullcontext,
            model_bwd_context=nullcontext(),
            config=SimpleNamespace(training=SimpleNamespace(empty_cache_before_backward=False)),
        )
        with patch.object(DiTTrainer, "preforward", side_effect=lambda batch: batch):
            loss, metrics = trainer.forward_backward_step({"samples": [{"values": torch.ones(2)}], "sample_count": 1})
        self.assertTrue(torch.isfinite(loss))
        self.assertIn("video_loss", metrics)
        self.assertIsNotNone(model.architecture.video_backbone.head.weight.grad)

    def test_condition_offload_cleanup_and_frozen_validation(self) -> None:
        """Restore encoder placement after an encoding failure and reject trainable encoders."""
        encoder = nn.Linear(2, 2).requires_grad_(False)
        encoder.to = Mock(return_value=encoder)
        condition = EncodedCondition(Mock(side_effect=RuntimeError("encoding failed")), (encoder,),
                                     torch.device("cpu"), collate_fn=list)
        with self.assertRaisesRegex(RuntimeError, "encoding failed"):
            condition.get_condition(samples=[{}])
        self.assertEqual(encoder.to.call_count, 2)
        self.assertEqual(encoder.to.call_args.kwargs, {"device": "cpu"})
        encoder.requires_grad_(True)
        with self.assertRaisesRegex(ValueError, "must be frozen"):
            EncodedCondition(Mock(), (encoder,), torch.device("cpu"), collate_fn=list)
