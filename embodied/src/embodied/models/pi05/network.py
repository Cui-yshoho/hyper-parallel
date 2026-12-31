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

"""π0.5 dual Gemma attention and adaptive action layers for the OpenPI LIBERO checkpoint."""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers import GemmaConfig, PaliGemmaConfig

from .modeling_gemma import GemmaExpert, PaliGemmaModel


class PaliGemma(nn.Module):
    """Keep the OpenPI LM head alias and the local vision and language modules."""

    def __init__(self):
        super().__init__()
        config = PaliGemmaConfig(
            text_config=dict(hidden_size=2048, intermediate_size=16384, num_attention_heads=8,
                             num_key_value_heads=1, num_hidden_layers=18, head_dim=256,
                             vocab_size=257152, hidden_act="gelu_pytorch_tanh"),
            image_token_index=257152,
        )
        config.vision_config.intermediate_size = 4304
        config.vision_config.projection_dim = 2048
        self.lm_head = nn.Linear(2048, 257152, bias=False)
        self.model = PaliGemmaModel(config)
        self.lm_head.weight = self.model.language_model.embed_tokens.weight
        self.requires_grad_(False)


class DualGemma(nn.Module):
    """Join both streams for training and cache the fixed visual prefix during denoising."""

    def __init__(self):
        super().__init__()
        self.paligemma = PaliGemma()
        cfg = GemmaConfig(hidden_size=1024, intermediate_size=4096, num_attention_heads=8,
                          num_key_value_heads=1, num_hidden_layers=18, head_dim=256,
                          vocab_size=257152, hidden_act="gelu_pytorch_tanh")
        self.gemma_expert = GemmaExpert(cfg)
        self.activation_checkpointing = False

    def forward(self, prefix, actions, condition, mask, positions, cache=None):
        """The frozen stream never sees action keys. Action queries can attend to both streams."""
        language = self.paligemma.model.language_model
        expert = self.gemma_expert.model
        cos, sin = language.rotary_emb(actions, positions)
        for i, (vlm, layer) in enumerate(zip(language.layers, expert.layers, strict=True)):
            args = (vlm, prefix, actions, condition, mask, cos, sin, None if cache is None else cache.layers[i])
            if self.activation_checkpointing and self.training and torch.is_grad_enabled():
                prefix, actions = checkpoint(layer, *args, use_reentrant=False)
            else:
                prefix, actions = layer(*args)
        return expert.norm(actions, condition)[0]
