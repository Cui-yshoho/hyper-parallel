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
from transformers import GemmaConfig, GemmaForCausalLM, PaliGemmaConfig, PaliGemmaModel
from transformers.models.gemma.modeling_gemma import apply_rotary_pos_emb, eager_attention_forward


class AdaptiveNorm(nn.Module):
    """Condition RMS normalization and the residual gate on flow time."""

    def __init__(self, width: int):
        super().__init__()
        self.dense = nn.Linear(width, 3 * width)

    def forward(self, hidden, condition):
        scale, shift, gate = self.dense(condition)[:, None].chunk(3, dim=-1)
        rms = torch.rsqrt(hidden.float().square().mean(dim=-1, keepdim=True) + 1e-6)
        return (hidden * rms * (1 + scale.float()) + shift.float()).to(hidden.dtype), gate.to(hidden.dtype)


def _project(layer, x):
    attn = layer.self_attn
    shape = (*x.shape[:2], -1, attn.head_dim)
    return tuple(proj(x).view(shape).transpose(1, 2) for proj in (attn.q_proj, attn.k_proj, attn.v_proj))


def _attention(attn, q, k, v, mask):
    output, _ = eager_attention_forward(attn, q, k, v, mask, attn.scaling)
    return output.flatten(2)


class ExpertLayer(nn.Module):
    """Run both attention streams in one call so FSDP owns a complete expert layer."""

    def __init__(self, layer, width):
        super().__init__()
        self.self_attn = layer.self_attn
        self.mlp = layer.mlp
        self.input_layernorm = AdaptiveNorm(width)
        self.post_attention_layernorm = AdaptiveNorm(width)

    def forward(self, vlm, prefix, actions, condition, mask, cos, sin, cache):
        normed, gate = self.input_layernorm(actions, condition)
        q, k, v = _project(self, normed)
        if cache is None:
            visual = _project(vlm, vlm.input_layernorm(prefix))
            q, k, v = (torch.cat(pair, dim=2) for pair in zip(visual, (q, k, v)))
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            attended = _attention(vlm.self_attn, q, k, v, mask)
            visual_out, action_out = attended.split((prefix.size(1), actions.size(1)), dim=1)
            prefix = prefix + vlm.self_attn.o_proj(visual_out)
            prefix = prefix + vlm.mlp(vlm.post_attention_layernorm(prefix))
        else:
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            k = torch.cat((cache.keys, k), dim=2)
            v = torch.cat((cache.values, v), dim=2)
            action_out = _attention(self.self_attn, q, k, v, mask)
        hidden = actions + self.self_attn.o_proj(action_out) * gate
        residual = hidden.clone()  # Preserve the reference residual gradient accumulation order.
        normalized, gate = self.post_attention_layernorm(hidden, condition)
        return prefix, residual + self.mlp(normalized) * gate


class PaliGemma(nn.Module):
    """Keep the OpenPI LM head alias and the Transformers vision and language modules."""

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
        self.model.language_model.set_attn_implementation("eager")
        self.requires_grad_(False)


class DualGemma(nn.Module):
    """Join both streams for training and cache the fixed visual prefix during denoising."""

    def __init__(self):
        super().__init__()
        self.paligemma = PaliGemma()
        cfg = GemmaConfig(hidden_size=1024, intermediate_size=4096, num_attention_heads=8,
                          num_key_value_heads=1, num_hidden_layers=18, head_dim=256,
                          vocab_size=257152, hidden_act="gelu_pytorch_tanh")
        self.gemma_expert = GemmaForCausalLM(cfg)
        self.gemma_expert.lm_head.requires_grad_(False)
        expert = self.gemma_expert.model
        expert.embed_tokens = None
        self.activation_checkpointing = False
        expert.layers = nn.ModuleList(ExpertLayer(layer, cfg.hidden_size) for layer in expert.layers)
        expert.norm = AdaptiveNorm(cfg.hidden_size)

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
