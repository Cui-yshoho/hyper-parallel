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

import numpy as np
import torch
from safetensors.torch import save_file

from ..conditioning import online_encoders, place_encoders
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
        net = self.architecture
        groups = [net.action_backbone, net.video_backbone]
        groups.extend(child for name, child in net.named_children()
                      if name not in ("action_backbone", "video_backbone"))
        return [p for group in groups for p in group.parameters() if p.requires_grad]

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
        self._setup(net, settings, device)
        self.model = self.objective_type(net, cfg["model_args"])
        self.encoders = place_encoders(self._offloaded_encoders(net.video_backbone),
                                       cfg.get("resident_encoders", []), device)

    @staticmethod
    def _setup(net, settings, device):
        net.to(device=device, dtype=torch.bfloat16).train()
        net.video_backbone.text_encoder.eval()
        net.video_backbone.vae.eval()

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
        for item in items:
            if isinstance(item["video"], list):
                item["video"] = torch.from_numpy(np.stack([np.asarray(frame) for frame in item["video"]]))
        with online_encoders(self.encoders, self.device) as timings:
            inputs = self.model.architecture.prepare_inputs(items)
        self.encoder_timings = timings
        return inputs, len(items)

    def optimizer(self, model: torch.nn.Module) -> torch.optim.Optimizer:
        """Keep native trainable-module selection."""
        return torch.optim.AdamW(model.clip_parameters(), lr=1e-4, betas=(0.9, 0.95),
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
        save_file(weights, str(path / f"checkpoint_step_{step}.safetensors"))
