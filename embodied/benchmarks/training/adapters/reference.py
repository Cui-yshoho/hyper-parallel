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

"""Matched single-device updates using upstream APIs, without WorldTrainer orchestration."""

from types import SimpleNamespace

import torch

from embodied.data.loader import Windows


class _Metrics(SimpleNamespace):
    """Only scalar loss and clipping norm are needed from LeRobot's update function."""

    def update_metrics(self, _values):
        """Per-policy diagnostics are not part of the matched objective."""


class Reference:
    """Use the same model assets and input adapter but a separate upstream optimization path."""

    def __init__(self, cfg, recipe, backend):
        from accelerate import Accelerator

        self.recipe = recipe
        self.model = recipe.model
        self.backend = backend
        self.shards = []
        self.step = 0
        self.name = cfg["model"]
        self.windows = Windows(recipe, cfg["training"], backend)
        self.limit = cfg["training"]["max_grad_norm"]
        self.acc = Accelerator(cpu=backend.kind == "cpu", mixed_precision="no", gradient_accumulation_steps=1)
        if self.acc.device.type != backend.kind or self.acc.num_processes != 1:
            raise ValueError("Expected a single device matching the reference plan")
        self.optimizer = self._optimizer()
        self.forward_target = self.model
        if self.name == "pi05":
            self.forward_target = self.model.policy
        if self.name in ("openwam_alpha", "fastwam", "cosmos3_edge"):
            self.forward_target = None
        self.observe_rng = None

    def _optimizer(self):
        if self.name == "groot_n17":
            return self.model.config.get_optimizer_preset().build(self.model.get_optim_params())
        if self.name in ("openwam_alpha", "cosmos3_edge"):
            from openwam.train.openwam_trainer import OpenWAMTrainer

            settings = SimpleNamespace(learning_rate=1e-4, weight_decay=0.01, adam_betas=(0.9, 0.95))
            self.cfg = SimpleNamespace(training=settings)
            self.architecture = self.model.architecture
            self.lambda_video = self.lambda_action = 1.0
            optimizer = OpenWAMTrainer.build_optimizer(self)
            for group in optimizer.param_groups:
                group["foreach"] = False
            self.compute = OpenWAMTrainer.compute_loss
            self.architecture = SimpleNamespace(prepare_inputs=lambda batch: batch[0],
                                                compute_loss=self.architecture.compute_loss)
            return optimizer
        if self.name == "fastwam":
            from fastwam.trainer import Wan22Trainer

            policy = self.recipe.policy
            Wan22Trainer._apply_dit_only_train_mode(policy)
            params = list(policy.dit.parameters()) + list(policy.proprio_encoder.parameters())
            return torch.optim.AdamW(params, lr=1e-4, weight_decay=0.01, betas=(0.9, 0.95), foreach=False)
        if self.name == "pi05":
            params = [p for p in self.model.policy.parameters() if p.requires_grad]
            return torch.optim.AdamW(params, lr=2.5e-5, betas=(0.9, 0.95), weight_decay=0.01, foreach=False)
        raise ValueError(f"No reference for {self.name}")

    def _wam(self, inputs):
        if self.observe_rng:
            self.observe_rng(None, None)
        if self.name == "fastwam":
            return self.recipe.policy.training_loss(inputs)
        result = self.compute(self, [inputs])
        return result["total"], {"loss_video": result["video"], "loss_action": result["action"]}

    def update(self) -> dict:
        """Read the next ordered window and run one update without sharding or a scheduler."""
        batches, ids = self.windows.fetch(self.step)
        (inputs, count), = batches
        if not count:
            raise ValueError("Empty supervision in reference")
        row = {"window_ids": ids, self.recipe.count_name: int(count)}
        if self.windows.sources:
            row["source_windows"] = self.windows.sources
        if self.name in ("groot_n17", "pi05"):
            from lerobot.scripts.lerobot_train import update_policy

            metrics, _ = update_policy(_Metrics(metrics={}), self.forward_target, inputs, self.optimizer,
                                       self.limit, accelerator=self.acc)
            row.update(loss=float(metrics.loss), grad_norm=float(metrics.grad_norm))
        else:
            self.optimizer.zero_grad(set_to_none=True)
            with self.acc.accumulate(self.model), self.acc.autocast():
                loss, pieces = self._wam(inputs)
                self.acc.backward(loss)
                norm = self.acc.clip_grad_norm_(self.model.parameters(), self.limit)
                self.optimizer.step()
            row.update({key: float(value) for key, value in pieces.items()})
            row.update(loss=float(loss.detach()), grad_norm=float(norm))
        if self.acc.optimizer_step_was_skipped or not self.acc.sync_gradients:
            raise RuntimeError("Incomplete upstream update")
        self.step += 1
        return dict(step=self.step, **row)
