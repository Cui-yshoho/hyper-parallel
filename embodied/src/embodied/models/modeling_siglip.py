# Copyright 2024 Google AI and The HuggingFace Team. All rights reserved.
# Copyright 2025 The HuggingFace Inc. team.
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

"""Frozen SigLIP and SigLIP2 towers adapted from Transformers for π0.5 and Edge video SFT."""

import torch
from torch import nn
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.models.siglip2.configuration_siglip2 import Siglip2VisionConfig
from transformers.models.siglip.modeling_siglip import SiglipMLP, SiglipVisionEmbeddings


class SiglipAttention(nn.Module):
    """Independent full attention within each image, without pooled classification tokens."""

    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = width // self.num_heads
        self.scale = self.head_dim**-0.5
        self.dropout = config.attention_dropout
        self.k_proj = nn.Linear(width, width)
        self.v_proj = nn.Linear(width, width)
        self.q_proj = nn.Linear(width, width)
        self.out_proj = nn.Linear(width, width)

    def forward(self, hidden_states):
        shape = (*hidden_states.shape[:2], self.num_heads, self.head_dim)
        q = self.q_proj(hidden_states).view(shape).transpose(1, 2)
        k = self.k_proj(hidden_states).view(shape).transpose(1, 2)
        v = self.v_proj(hidden_states).view(shape).transpose(1, 2)
        x = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, scale=self.scale, dropout_p=self.dropout if self.training else 0.,
        )
        return self.out_proj(x.transpose(1, 2).contiguous().view_as(hidden_states))


class SiglipEncoderLayer(nn.Module):
    def __init__(self, config, mlp):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.self_attn = SiglipAttention(config)
        self.layer_norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = mlp(config)

    def forward(self, hidden_states):
        x = hidden_states + self.self_attn(self.layer_norm1(hidden_states))
        return x + self.mlp(self.layer_norm2(x))


class SiglipVisionModel(nn.Module):
    """Preserve embeddings, encoder.layers and post_layernorm in the upstream checkpoint layout."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        if config.vision_use_head:
            raise ValueError("Training uses the unpooled SigLIP patch sequence")
        # The Edge snapshot overrides model_type with its own vision identifier.
        if isinstance(config, Siglip2VisionConfig):
            from transformers.models.siglip2.modeling_siglip2 import Siglip2MLP, Siglip2VisionEmbeddings

            self.embeddings = Siglip2VisionEmbeddings(config)
            mlp = Siglip2MLP
        else:
            self.embeddings = SiglipVisionEmbeddings(config)
            mlp = SiglipMLP
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList(SiglipEncoderLayer(config, mlp) for _ in range(config.num_hidden_layers))
        self.post_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(self, pixel_values, *, spatial_shapes=None):
        x = self.embeddings(pixel_values) if spatial_shapes is None else self.embeddings(pixel_values, spatial_shapes)
        for layer in self.encoder.layers:
            x = layer(x)
        return BaseModelOutputWithPooling(last_hidden_state=self.post_layernorm(x))
