# Copyright 2024 Google Inc. HuggingFace Inc. team. All rights reserved.
# Copyright 2024 the HuggingFace Inc. team. All rights reserved.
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

"""Gemma and PaliGemma training paths adapted from Transformers 5.22.2 for the OpenPI expert."""

import torch
from torch import nn
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.gemma.modeling_gemma import (
    GemmaMLP, GemmaRMSNorm, GemmaRotaryEmbedding, GemmaTextScaledWordEmbedding, apply_rotary_pos_emb, repeat_kv,
)
from transformers.models.paligemma.modeling_paligemma import PaliGemmaMultiModalProjector

from ..modeling_siglip import SiglipVisionModel


class AdaptiveNorm(nn.Module):
    """Condition RMS normalization and the residual gate on flow time."""

    def __init__(self, width: int):
        super().__init__()
        self.dense = nn.Linear(width, 3 * width)

    def forward(self, hidden, condition):
        scale, shift, gate = self.dense(condition)[:, None].chunk(3, dim=-1)
        rms = torch.rsqrt(hidden.float().square().mean(dim=-1, keepdim=True) + 1e-6)
        return (hidden * rms * (1 + scale.float()) + shift.float()).to(hidden.dtype), gate.to(hidden.dtype)


class GemmaAttention(nn.Module):
    """Expose projections and eager GQA separately so both experts share a single softmax."""

    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        width = config.hidden_size
        q = config.num_attention_heads * self.head_dim
        kv = config.num_key_value_heads * self.head_dim
        self.q_proj = nn.Linear(width, q, bias=config.attention_bias)
        self.k_proj = nn.Linear(width, kv, bias=config.attention_bias)
        self.v_proj = nn.Linear(width, kv, bias=config.attention_bias)
        self.o_proj = nn.Linear(q, width, bias=config.attention_bias)

    def project(self, x):
        shape = (*x.shape[:2], -1, self.head_dim)
        return tuple(proj(x).view(shape).transpose(1, 2) for proj in (self.q_proj, self.k_proj, self.v_proj))

    def attend(self, q, k, v, mask):
        k = repeat_kv(k, self.num_key_value_groups)
        v = repeat_kv(v, self.num_key_value_groups)
        scores = torch.matmul(q, k.transpose(2, 3)) * self.scaling
        weights = torch.softmax(scores + mask, dim=-1, dtype=torch.float32).to(q.dtype)
        return torch.matmul(weights, v).transpose(1, 2).contiguous().flatten(2)

    def forward(self, hidden_states, position_embeddings, attention_mask, cache):
        q, k, v = self.project(hidden_states)
        q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        return self.o_proj(self.attend(q, k, v, attention_mask))


class GemmaDecoderLayer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.self_attn = GemmaAttention(config, layer_idx)
        self.mlp = GemmaMLP(config)
        self.input_layernorm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden_states, position_embeddings, attention_mask, cache):
        x = hidden_states + self.self_attn(self.input_layernorm(hidden_states), position_embeddings,
                                           attention_mask, cache)
        return x + self.mlp(self.post_attention_layernorm(x))


class ExpertLayer(nn.Module):
    """One flow-conditioned Gemma block and its optional bidirectional prefix update."""

    def __init__(self, config, layer_idx):
        super().__init__()
        self.self_attn = GemmaAttention(config, layer_idx)
        self.mlp = GemmaMLP(config)
        self.input_layernorm = AdaptiveNorm(config.hidden_size)
        self.post_attention_layernorm = AdaptiveNorm(config.hidden_size)

    def forward(self, vlm, prefix, actions, condition, mask, cos, sin, cache):
        normed, gate = self.input_layernorm(actions, condition)
        q, k, v = self.self_attn.project(normed)
        if cache is None:
            visual = vlm.self_attn.project(vlm.input_layernorm(prefix))
            q, k, v = (torch.cat(pair, dim=2) for pair in zip(visual, (q, k, v)))
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            attended = vlm.self_attn.attend(q, k, v, mask)
            visual_out, action_out = attended.split((prefix.size(1), actions.size(1)), dim=1)
            prefix = prefix + vlm.self_attn.o_proj(visual_out)
            prefix = prefix + vlm.mlp(vlm.post_attention_layernorm(prefix))
        else:
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            k = torch.cat((cache.keys, k), dim=2)
            v = torch.cat((cache.values, v), dim=2)
            action_out = self.self_attn.attend(q, k, v, mask)
        hidden = actions + self.self_attn.o_proj(action_out) * gate
        residual = hidden.clone()  # Preserve the reference residual gradient accumulation order.
        normalized, gate = self.post_attention_layernorm(hidden, condition)
        return prefix, residual + self.mlp(normalized) * gate


class GemmaModel(nn.Module):
    """Frozen language stream with a single prefix prefill for action inference."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_tokens = GemmaTextScaledWordEmbedding(
            config.vocab_size, config.hidden_size, config.pad_token_id, embed_scale=config.hidden_size**0.5,
        )
        self.layers = nn.ModuleList(GemmaDecoderLayer(config, i) for i in range(config.num_hidden_layers))
        self.norm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = GemmaRotaryEmbedding(config)

    def forward(self, inputs_embeds, position_ids, attention_mask, use_cache=False):
        cache = DynamicCache(config=self.config) if use_cache else None
        x = inputs_embeds
        rotary = self.rotary_emb(x, position_ids)
        for layer in self.layers:
            x = layer(x, rotary, attention_mask, cache)
        return BaseModelOutputWithPast(last_hidden_state=self.norm(x), past_key_values=cache)


class PaliGemmaModel(nn.Module):
    """Expose image and language features independently for camera and prompt packing."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.vision_tower = SiglipVisionModel(config.vision_config)
        self.multi_modal_projector = PaliGemmaMultiModalProjector(config)
        self.language_model = GemmaModel(config.text_config)

    def get_image_features(self, pixel_values):
        features = self.vision_tower(pixel_values)
        features.pooler_output = self.multi_modal_projector(features.last_hidden_state)
        return features


class GemmaExpert(nn.Module):
    """Keep the checkpoint LM head without allocating a discarded token embedding."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(ExpertLayer(config, i) for i in range(config.num_hidden_layers))
        self.model.norm = AdaptiveNorm(config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False).requires_grad_(False)
