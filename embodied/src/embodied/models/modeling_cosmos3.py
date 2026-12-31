# Copyright 2025 The NVIDIA Team and The HuggingFace Team. All rights reserved.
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

"""Cosmos3 Edge video training, adapted from Diffusers transformer_cosmos3.py at 6ad35739."""

import torch
from torch import nn
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.attention_dispatch import dispatch_attention_fn
from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from diffusers.models.modeling_utils import ModelMixin
from diffusers.models.transformers import transformer_cosmos3 as cosmos


def _rotate(x, cos, sin):
    left, right = x.chunk(2, dim=-1)
    return x * cos[:, None] + torch.cat((-right, left), dim=-1) * sin[:, None]


class Cosmos3PackedMoTAttention(cosmos.Cosmos3PackedMoTAttention):
    """Causal text keys and separately normalized keys for video generation."""

    def forward(self, und_seq, gen_seq, rotary_emb):
        heads = (-1, self.num_attention_heads, self.head_dim)
        kv = (-1, self.num_key_value_heads, self.head_dim)
        q = self.to_q(und_seq).view(heads)
        k = self.to_k(und_seq).view(kv)
        v = self.to_v(und_seq).view(kv)
        q_gen = self.add_q_proj(gen_seq).view(heads)
        k_gen = self.add_k_proj(gen_seq).view(kv)
        v_gen = self.add_v_proj(gen_seq).view(kv)
        # Keep projection and rotation order for gradients shared by both paths.
        text_keys = self.k_norm_und_for_gen(k)
        q_gen = self.norm_added_q(q_gen)
        k_gen = self.norm_added_k(k_gen)
        cos, sin, cos_gen, sin_gen = rotary_emb
        q, k = _rotate(q, cos, sin), _rotate(k, cos, sin)
        text_keys = _rotate(text_keys, cos, sin)
        q_gen, k_gen = _rotate(q_gen, cos_gen, sin_gen), _rotate(k_gen, cos_gen, sin_gen)
        text = dispatch_attention_fn(q[None], k[None], v[None], is_causal=True, enable_gqa=True)
        keys, values = torch.cat((text_keys, k_gen)), torch.cat((v, v_gen))
        video = dispatch_attention_fn(q_gen[None], keys[None], values[None], is_causal=False, enable_gqa=True)
        return self.to_out(text[0].flatten(1)), self.to_add_out(video[0].flatten(1))


class Cosmos3VLTextMoTDecoderLayer(nn.Module):
    """One understanding/generation block, including both residual paths."""

    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.self_attn = Cosmos3PackedMoTAttention(
            width, config.head_dim, config.num_attention_heads, config.num_key_value_heads,
            config.attention_bias, config.rms_norm_eps, qk_norm_for_text=False,
            use_und_k_norm_for_gen=True, norm_type="nemotron_rms_norm",
        )
        self.mlp = cosmos.Cosmos3VLTextMLP(width, config.intermediate_size, config.hidden_act)
        self.mlp_moe_gen = cosmos.Cosmos3VLTextMLP(width, config.intermediate_size, config.hidden_act)
        self.input_layernorm = cosmos.Cosmos3NemotronRMSNorm(width, config.rms_norm_eps)
        self.input_layernorm_moe_gen = cosmos.Cosmos3NemotronRMSNorm(width, config.rms_norm_eps)
        self.post_attention_layernorm = cosmos.Cosmos3NemotronRMSNorm(width, config.rms_norm_eps)
        self.post_attention_layernorm_moe_gen = cosmos.Cosmos3NemotronRMSNorm(width, config.rms_norm_eps)

    def forward(self, und_seq, gen_seq, rotary_emb):
        text, video = self.self_attn(self.input_layernorm(und_seq), self.input_layernorm_moe_gen(gen_seq), rotary_emb)
        text = und_seq + text
        video = gen_seq + video
        return (text + self.mlp(self.post_attention_layernorm(text)),
                video + self.mlp_moe_gen(self.post_attention_layernorm_moe_gen(video)))


class Cosmos3OmniTransformer(ModelMixin, ConfigMixin):
    """Edge Nemotron weights shared by video SFT and the joint OpenWAM recipe."""

    _supports_gradient_checkpointing = True
    _no_split_modules = ["Cosmos3VLTextMoTDecoderLayer"]
    _keep_in_fp32_modules = ["time_embedder"]
    ignore_for_config = ["dtype"]

    @register_to_config
    def __init__(
        self, attention_bias=False, attention_dropout=0., dtype="bfloat16", head_dim=128,
        hidden_size=2048, intermediate_size=9216, base_fps=24, enable_fps_modulation=True,
        latent_channel=48, unified_3d_mrope_reset_spatial_ids=True, unified_3d_mrope_temporal_modality_margin=15000,
        latent_patch_size=2, num_attention_heads=16, num_hidden_layers=28, num_key_value_heads=8,
        patch_latent_dim=192, rms_norm_eps=1e-5, rope_scaling=None, rope_theta=100000000.,
        action_dim=None, action_gen=False, num_embodiment_domains=32, sound_dim=None, sound_gen=False,
        sound_latent_fps=25., timestep_scale=0.001, vocab_size=131072, hidden_act="relu2", qk_norm_for_text=False,
        use_und_k_norm_for_gen=True, rope_axes_dim=None, backbone_type="cosmos3_edge_nemotron_dense",
        temporal_compression_factor=4,
    ):
        super().__init__()
        if (backbone_type != "cosmos3_edge_nemotron_dense" or hidden_act != "relu2" or qk_norm_for_text
                or not use_und_k_norm_for_gen or sound_gen or attention_dropout):
            raise ValueError("Expected the Cosmos3-Edge Nemotron video configuration")
        if rope_axes_dim is None:
            rope_axes_dim = (rope_scaling or {}).get("mrope_section", [24, 20, 20])
            self.register_to_config(rope_axes_dim=rope_axes_dim)
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList(Cosmos3VLTextMoTDecoderLayer(self.config) for _ in range(num_hidden_layers))
        self.norm = cosmos.Cosmos3NemotronRMSNorm(hidden_size, rms_norm_eps)
        self.norm_moe_gen = cosmos.Cosmos3NemotronRMSNorm(hidden_size, rms_norm_eps)
        self.rotary_emb = cosmos.Cosmos3VLTextRotaryEmbedding(head_dim, rope_theta, rope_axes_dim)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.proj_in = nn.Linear(patch_latent_dim, hidden_size)
        self.proj_out = nn.Linear(hidden_size, patch_latent_dim)
        self.time_proj = Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0)
        self.time_embedder = TimestepEmbedding(in_channels=256, time_embed_dim=hidden_size)
        # These weights are present in the Edge snapshot but never enter the video loss.
        if action_gen:
            self.action_proj_in = cosmos.DomainAwareLinear(action_dim, hidden_size, num_embodiment_domains)
            self.action_proj_out = cosmos.DomainAwareLinear(hidden_size, action_dim, num_embodiment_domains)
            self.action_modality_embed = nn.Parameter(torch.zeros(hidden_size))
        self.gradient_checkpointing = False

    def forward(self, input_ids, text_indexes, position_ids, und_len, sequence_length, vision_tokens,
                vision_token_shapes, vision_sequence_indexes, vision_mse_loss_indexes, vision_timesteps,
                vision_noisy_frame_indexes, return_dict=True):
        text = self.embed_tokens(input_ids)
        x = text.new_zeros(sequence_length, self.config.hidden_size)
        x[text_indexes] = text
        patches, shapes = cosmos.Cosmos3OmniTransformer._patchify_and_pack_latents(self, vision_tokens)
        projected = self.proj_in(patches)
        step = self.time_proj(vision_timesteps * self.config.timestep_scale)
        time = self.time_embedder(step.to(next(self.time_embedder.parameters()).dtype))
        x[vision_sequence_indexes] = cosmos.Cosmos3OmniTransformer._apply_timestep_embeds_to_noisy_tokens(
            self, projected, time.to(text.dtype), vision_noisy_frame_indexes, vision_token_shapes,
        )
        cos, sin = self.rotary_emb(position_ids.unsqueeze(1), device=x.device, dtype=x.dtype)
        rotary = (cos[0, :und_len], sin[0, :und_len], cos[0, und_len:], sin[0, und_len:])
        text, video = x[:und_len], x[und_len:]
        for layer in self.layers:
            if self.gradient_checkpointing and torch.is_grad_enabled():
                text, video = self._gradient_checkpointing_func(layer.__call__, text, video, rotary)
            else:
                text, video = layer(text, video, rotary)
        x = torch.cat((self.norm(text), self.norm_moe_gen(video)))
        velocity = self.proj_out(x[vision_mse_loss_indexes])
        sample = cosmos.Cosmos3OmniTransformer._unpatchify_and_unpack_latents(
            self, velocity, vision_token_shapes, vision_noisy_frame_indexes, shapes,
        )
        if not return_dict:
            return sample, None, None
        return cosmos.Cosmos3OmniTransformerOutput(sample=sample, sound=None, action=None)
