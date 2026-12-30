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

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        """Supervise only the tokens selected by the NVIDIA dialog processor."""
        with torch.autocast(inputs["input_ids"].device.type, dtype=torch.bfloat16):
            output = self.backbone(**inputs, use_cache=False, return_dict=True)
        return output.loss, {}


class Recipe:
    """VideoPhy-2 SFT, independent of action prediction and video diffusion."""

    count_name = "supervised_tokens"
    objective = Reasoner

    def __init__(self, cfg: dict, device: torch.device):
        from cosmos_framework.configs.base.reasoner.experiment.videophy2_dataflow_roles import VideoPhy2Processor
        from cosmos_framework.data.reasoner.processors.factory import build_processor
        from cosmos_framework.trainer.optimization.lr_scheduler import LambdaWarmUpCosineScheduler

        self.device = device
        self.dataset = VideoDialogs(Path(cfg["data"]["path"]))
        self.root = Path(cfg["pretrained"])
        self.processor = VideoPhy2Processor(build_processor(str(self.root), config_variant="hf"))
        backbone = self.load_backbone()
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model = self.objective(backbone).to(device)
        self.lr = cfg["model_args"]["lr"]
        self.schedule = LambdaWarmUpCosineScheduler(
            warm_up_steps=[5], cycle_lengths=[cfg["model_args"]["schedule_steps"]], f_start=[0.05],
            f_min=[0.1], f_max=[1.0],
        )

    def load_backbone(self) -> nn.Module:
        """Load the indexed native snapshot with NVIDIA's strict key mapping."""
        from cosmos_framework.checkpoint.formats.huggingface import load_vlm_model
        from cosmos_framework.model.reasoner.edge import Cosmos3EdgeConfig, Cosmos3EdgeForConditionalGeneration
        from transformers.modeling_utils import no_init_weights

        config = Cosmos3EdgeConfig.from_pretrained(self.root, local_files_only=True)
        # The nested text config otherwise silently creates BF16 master parameters.
        config.text_config.dtype = torch.float32
        with no_init_weights():
            backbone = Cosmos3EdgeForConditionalGeneration._from_config(
                config, dtype=torch.float32, attn_implementation="sdpa",
            )
        load_vlm_model(backbone, str(self.root), credential_path=None, parallel_dims=None)
        return backbone

    def host_batch(self, samples: list) -> tuple[dict, int]:
        """Keep the full answer and count its labels after the causal shift."""
        sample, = samples
        features = self.processor.process(sample)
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
        return float(self.lr * self.schedule(step))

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
