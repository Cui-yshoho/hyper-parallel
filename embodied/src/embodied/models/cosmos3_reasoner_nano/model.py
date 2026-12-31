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

"""Cosmos3-Nano Reasoner SFT using NVIDIA's merged Qwen3-VL checkpoint format."""

import torch
from torch import nn

from ..cosmos3_reasoner_edge.model import Reasoner, Recipe as VideoRecipe


class NanoReasoner(Reasoner):
    """Shard decoder blocks independently and keep the multimodal projectors trainable."""

    reshard_units_after_forward = True

    def freeze_encoder(self) -> None:
        """Apply the NVIDIA Qwen3-VL vision freeze boundary."""
        visual = self.backbone.model.visual
        for module in (visual.patch_embed, visual.blocks, visual.pos_embed):
            module.requires_grad_(False)

    @staticmethod
    def answer_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Preserve Qwen3-VL's full sequence layout with an ignored final prediction."""
        targets = nn.functional.pad(labels, (0, 1), value=-100)[:, 1:]
        return nn.functional.cross_entropy(logits.float().flatten(0, 1), targets.reshape(-1))

    def fsdp_units(self) -> tuple:
        """Limit the unsharded FP32 working set on each rank."""
        decoder = self.backbone.model.language_model
        return (decoder.embed_tokens, *decoder.layers, self.backbone.lm_head)


class Recipe(VideoRecipe):
    """Share the VideoPhy-2 processor, causal loss and schedule with the Edge task."""

    objective = NanoReasoner

    def load_backbone(self) -> nn.Module:
        """Reject incomplete conversions and avoid silently initialized trainable weights."""
        from ..modeling_qwen3_vl import Qwen3VLForConditionalGeneration

        model, info = Qwen3VLForConditionalGeneration.from_pretrained(
            self.root, local_files_only=True, dtype=torch.float32, attn_implementation="sdpa",
            output_loading_info=True,
        )
        if any(info.values()):
            raise ValueError(f"Incomplete Cosmos3-Nano conversion: {info}")
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        return model.float().train()
