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

"""OpenWAM-α native video and action flow matching."""

import shutil
from pathlib import Path

import torch
from openwam.dataloader.collate import openwam_collate
from openwam.train.utils.optimizer_groups import build_trainable_parameters

from ..conditioning import online_encoders
from .checkpoint import load_architecture
from .processor import build_data


class JointObjective(torch.nn.Module):
    """Call the joint loss inside the root forward so sharding hooks run."""

    def __init__(self, architecture, options: dict):
        super().__init__()
        self.architecture = architecture
        self.options = options

    def clip_parameters(self):
        """Match OpenWAMTrainer's action-first optimizer order for the finite-precision norm."""
        return build_trainable_parameters(self)

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        """Retain native weighting and report uncombined components."""
        result = self.architecture.compute_loss(**inputs, lambda_video=self.options["video_weight"],
                                                lambda_action=self.options["action_weight"])
        return result["loss"], {key: result[key].detach() for key in ("loss_video", "loss_action")}


class Recipe:
    """Prepare frozen conditions separately from the trainable joint forward."""

    count_name = "samples"
    objective_type = JointObjective

    def __init__(self, cfg: dict, device: torch.device):
        self.dataset, self.process = build_data(Path(cfg["data"]["path"]))
        self.device = device
        self.source = Path(cfg["pretrained"])
        self.data_meta = Path(cfg["data"]["path"]) / "meta"
        net, settings = self._load(self.source)
        net.set_dtype_device(dtype=torch.bfloat16, device=device)
        net.train()
        net.freeze_modules(names=settings.model.freeze)
        net.init_training_schedulers()
        net.set_training_runtime(use_gradient_checkpointing=True)
        self.model = self.objective_type(net, cfg["model_args"])
        self.collate = openwam_collate if getattr(net.video_backbone, "accepts_uint8_clips", False) else list
        self.encoders = self._offloaded_encoders(net.video_backbone)
        if any(p.requires_grad for module in self.encoders.values() for p in module.parameters()):
            raise ValueError("OpenWAM online encoders must be frozen")

    @staticmethod
    def _load(source):
        return load_architecture(source)

    @staticmethod
    def _offloaded_encoders(backbone):
        return {"text_encoder": backbone.text_encoder, "vae": backbone.vae}

    @torch.no_grad()
    def batch(self, samples: list) -> tuple[dict, int]:
        """Return encoded conditions and a sample count for the native mean."""
        items = [self.process(sample)[0] for sample in samples]
        with online_encoders(self.encoders, self.device) as timings:
            inputs = self.model.architecture.prepare_inputs(self.collate(items))
        self.encoder_timings = timings
        return inputs, len(items)

    def optimizer(self, model: torch.nn.Module) -> torch.optim.Optimizer:
        """Keep native trainable-module selection."""
        return torch.optim.AdamW(build_trainable_parameters(model), lr=1e-4, betas=(0.9, 0.95),
                                 weight_decay=0.01, foreach=False)

    def _export_config(self, path):
        shutil.copy2(self.source / "config.yaml", path)
        shutil.copytree(self.source / "tokenizer", path / "tokenizer")

    def export(self, state: dict, path: Path, step: int) -> None:
        """Write a self-contained OpenWAM checkpoint directory."""
        self._export_config(path)
        for file in ("conversion.json", "libero_normalization_stats.npy"):
            shutil.copy2(self.data_meta / file, path)
        weights = {k.removeprefix("architecture."): v for k, v in state.items()}
        self.model.architecture.save_checkpoint(str(path / f"checkpoint_step_{step}.safetensors"), state_dict=weights)
