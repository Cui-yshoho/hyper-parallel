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

"""Standalone text generation SFT with NVIDIA's Cosmos3-Edge Reasoner."""

import shutil
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import VideoDialogs


class Reasoner(nn.Module):
    """Use the official shifted causal loss with FP32 optimizer parameters."""

    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.freeze_encoder()

    def freeze_encoder(self) -> None:
        """Freeze the Edge visual tower, keeping its separate projector trainable."""
        self.backbone.visual.requires_grad_(False)

    @staticmethod
    def answer_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Align each answer token with the preceding prediction, skipping masked prompts."""
        return nn.functional.cross_entropy(logits[:, :-1].float().flatten(0, 1), labels[:, 1:].flatten())

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        """Run the multimodal backbone and supervise the answer and its end token."""
        features = inputs.copy()
        labels = features.pop("labels")
        with torch.autocast(labels.device.type, dtype=torch.bfloat16):
            output = self.backbone(**features, use_cache=False, return_dict=True)
            loss = self.answer_loss(output.logits, labels)
        return loss, {}


class Recipe:
    """VideoPhy-2 SFT, independent of action prediction and video diffusion."""

    count_name = "supervised_tokens"
    objective = Reasoner

    def __init__(self, cfg: dict, device: torch.device):
        from .processor import load_processor

        self.device = device
        self.dataset = VideoDialogs(Path(cfg["data"]["path"]))
        self.root = Path(cfg["pretrained"])
        self.processor = load_processor(self.root)
        backbone = self.load_backbone()
        self.model = self.objective(backbone).to(device)
        self.lr = cfg["model_args"]["lr"]
        self.horizon = cfg["model_args"]["schedule_steps"]

    def load_backbone(self) -> nn.Module:
        """Restore the native snapshot or an exported Edge model without Cosmos Framework."""
        from .backbone import load_edge

        return load_edge(self.root)

    def host_batch(self, samples: list) -> tuple[dict, int]:
        """Keep the full answer and count its labels after the causal shift."""
        from .processor import process

        sample, = samples
        features = process(self.processor, sample)
        ids, labels = features["input_ids"], features["labels"]
        if ids.numel() > 16000:
            raise ValueError("VideoPhy-2 dialog exceeds 16000 tokens")
        count = int(labels[1:].ne(-100).sum())
        if not count:
            raise ValueError("No supervised answer tokens")
        inputs = {key: features[key].unsqueeze(0) for key in ("input_ids", "labels", "attention_mask")}
        inputs.update({key: features[key] for key in ("pixel_values_videos", "video_grid_thw")})
        return inputs, count

    def batch(self, samples: list) -> tuple[dict, int]:
        """Move the prepared dialog to the training device."""
        inputs, count = self.host_batch(samples)
        return {key: value.to(self.device) for key, value in inputs.items()}, count

    def learning_rate(self, step: int) -> float:
        """Evaluate the NVIDIA VideoPhy-2 schedule at the number of completed updates."""
        if step < 5:
            return self.lr * (0.19 * step + 0.05)
        phase = min((step - 5) / (self.horizon - 5), 1.)
        return float(self.lr * (0.1 + 0.45 * (1 + np.cos(phase * np.pi))))

    def optimizer(self, model: nn.Module) -> torch.optim.Optimizer:
        """Use the VideoPhy-2 launch TOML settings for the projector and language model."""
        return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=self.lr,
                                 betas=(0.9, 0.95), weight_decay=0.1, eps=1e-8, foreach=False)

    def export(self, state: dict, path: Path, step: int) -> None:
        """Write a native HF Reasoner checkpoint with the original processor assets."""
        weights = {key.removeprefix("backbone."): value for key, value in state.items()}
        self.model.backbone.save_pretrained(path, state_dict=weights)
        for name in ("chat_template.jinja", "chat_template.json", "merges.txt", "vocab.json", "tokenizer.json",
                     "tokenizer_config.json", "special_tokens_map.json",
                     "processor_config.json", "preprocessor_config.json", "video_preprocessor_config.json"):
            if (self.root / name).is_file():
                shutil.copyfile(self.root / name, path / name)
