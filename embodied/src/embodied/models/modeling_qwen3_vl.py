# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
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

"""Qwen3-VL for GR00T features and Nano video SFT, adapted from Transformers 4.57.1 and 5.22.2."""

import torch
from torch import nn
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.models.qwen3_vl import modeling_qwen3_vl as hf


# Transformers 5 changed vision interpolation, RoPE inputs and the causal mask API.
_V5 = hasattr(hf, "get_vision_interpolation_indices_and_weights")


class Qwen3VLVisionAttention(hf.Qwen3VLVisionAttention):
    """Keep each camera or temporal patch independent in the packed visual stream."""

    def forward(self, hidden_states, lengths, position_embeddings):
        seq = hidden_states.size(0)
        q, k, v = self.qkv(hidden_states).reshape(seq, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        q, k = hf.apply_rotary_pos_emb_vision(q, k, *position_embeddings)
        chunks = [x.transpose(0, 1).unsqueeze(0).split(lengths, dim=2) for x in (q, k, v)]
        outputs = [sdpa_attention_forward(self, *chunk, attention_mask=None, scaling=self.scaling,
                                          is_causal=False)[0] for chunk in zip(*chunks, strict=True)]
        return self.proj(torch.cat(outputs, dim=1).reshape(seq, -1).contiguous())


class Qwen3VLVisionBlock(GradientCheckpointingLayer):
    def __init__(self, config):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.attn = Qwen3VLVisionAttention(config)
        self.mlp = hf.Qwen3VLVisionMLP(config)

    def forward(self, hidden_states, lengths, position_embeddings):
        hidden_states = hidden_states + self.attn(self.norm1(hidden_states), lengths, position_embeddings)
        return hidden_states + self.mlp(self.norm2(hidden_states))


class Qwen3VLVisionModel(hf.Qwen3VLPreTrainedModel):
    """Embed patches once and merge the selected intermediate features for DeepStack."""

    config_class = hf.Qwen3VLVisionConfig

    def __init__(self, config):
        super().__init__(config)
        self.spatial_merge_size = config.spatial_merge_size
        self.spatial_merge_unit = self.spatial_merge_size**2
        self.num_grid_per_side = int(config.num_position_embeddings**0.5)
        self.position_weights = None
        self.patch_embed = hf.Qwen3VLVisionPatchEmbed(config)
        self.pos_embed = nn.Embedding(config.num_position_embeddings, config.hidden_size)
        self.rotary_pos_emb = hf.Qwen3VLVisionRotaryEmbedding(
            config if _V5 else config.hidden_size // config.num_heads // 2
        )
        self.blocks = nn.ModuleList(Qwen3VLVisionBlock(config) for _ in range(config.depth))
        self.merger = hf.Qwen3VLVisionPatchMerger(config, use_postshuffle_norm=False)
        self.deepstack_visual_indexes = config.deepstack_visual_indexes
        self.deepstack_merger_list = nn.ModuleList(
            hf.Qwen3VLVisionPatchMerger(config, use_postshuffle_norm=True) for _ in self.deepstack_visual_indexes
        )
        self.gradient_checkpointing = False
        self.post_init()

    def _positions(self, x, grid):
        if _V5:
            if self.position_weights is None:
                indices, weights = hf.get_vision_interpolation_indices_and_weights(
                    grid, num_grid_per_side=self.num_grid_per_side, mode="bilinear", align_corners=True,
                    spatial_merge_size=self.spatial_merge_size, kwargs={},
                )
            else:
                # Isaac's Transformers 4.57 checkpoint adds FP32 positions to BF16 patches.
                indices, weights = self.position_weights(grid, self.num_grid_per_side, self.spatial_merge_size)
                x = x.float()
            ids = hf.get_vision_position_ids(grid, self.spatial_merge_size, kwargs={})
            pos = (self.pos_embed(indices) * weights[:, :, None]).sum(1)
            x = x + pos.to(x.dtype)
            return x, self.rotary_pos_emb(x, ids)
        x = x + hf.Qwen3VLVisionModel.fast_pos_embed_interpolate(self, grid)
        rotary = hf.Qwen3VLVisionModel.rot_pos_emb(self, grid).reshape(x.size(0), -1)
        angles = torch.cat((rotary, rotary), dim=-1)
        return x, (angles.cos(), angles.sin())

    def forward(self, hidden_states, grid_thw):
        x, rotary = self._positions(self.patch_embed(hidden_states), grid_thw)
        lengths = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]).tolist()
        deepstack = []
        for index, block in enumerate(self.blocks):
            x = block(x, lengths, rotary)
            if index in self.deepstack_visual_indexes:
                merger = self.deepstack_merger_list[self.deepstack_visual_indexes.index(index)]
                deepstack.append(merger(x))
        return self.merger(x), deepstack


class Qwen3VLTextAttention(hf.Qwen3VLTextAttention):
    """Full sequence causal attention for training, without a generation cache."""

    def forward(self, hidden_states, position_embeddings, attention_mask):
        shape = (*hidden_states.shape[:2], -1, self.head_dim)
        q = self.q_norm(self.q_proj(hidden_states).view(shape)).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(shape)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(shape).transpose(1, 2)
        q, k = hf.apply_rotary_pos_emb(q, k, *position_embeddings)
        output, weights = sdpa_attention_forward(self, q, k, v, attention_mask, scaling=self.scaling,
                                                 dropout=self.attention_dropout if self.training else 0.)
        return self.o_proj(output.flatten(2).contiguous()), weights


class Qwen3VLTextDecoderLayer(GradientCheckpointingLayer):
    """Keep each decoder block a separate FSDP and recomputation boundary."""

    def __init__(self, config, layer_idx):
        super().__init__()
        self.self_attn = Qwen3VLTextAttention(config, layer_idx)
        self.mlp = hf.Qwen3VLTextMLP(config)
        self.input_layernorm = hf.Qwen3VLTextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = hf.Qwen3VLTextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden_states, position_embeddings, attention_mask):
        attended, _ = self.self_attn(self.input_layernorm(hidden_states), position_embeddings, attention_mask)
        hidden_states = hidden_states + attended
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


class Qwen3VLTextModel(hf.Qwen3VLPreTrainedModel):
    config_class = hf.Qwen3VLTextConfig

    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(Qwen3VLTextDecoderLayer(config, i) for i in range(config.num_hidden_layers))
        self.norm = hf.Qwen3VLTextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = hf.Qwen3VLTextRotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        self.post_init()

    def forward(self, inputs_embeds, attention_mask, position_ids, visual_pos_masks, deepstack_visual_embeds,
                *, pre_norm=False):
        x = inputs_embeds
        text_ids = position_ids[0]
        if position_ids.size(0) == 4:
            position_ids = position_ids[1:]
        elif _V5:
            text_ids = None
        kwargs = {} if _V5 else {"cache_position": torch.arange(x.size(1), device=x.device)}
        mask = hf.create_causal_mask(self.config, x, attention_mask, past_key_values=None,
                                     position_ids=text_ids, **kwargs)
        rotary = self.rotary_emb(x, position_ids)
        for i, layer in enumerate(self.layers):
            x = layer(x, position_embeddings=rotary, attention_mask=mask)
            if pre_norm and i == len(self.layers) - 1:
                # N1.7 selects this decoder output before DeepStack and the final norm.
                return x
            if i < len(deepstack_visual_embeds):
                x = hf.Qwen3VLTextModel._deepstack_process(self, x, visual_pos_masks, deepstack_visual_embeds[i])
        return self.norm(x)


class Qwen3VLModel(hf.Qwen3VLPreTrainedModel):
    """A training example contains either camera images or a video."""

    config_class = hf.Qwen3VLConfig
    if _V5:
        get_vision_position_ids = hf.Qwen3VLModel.get_vision_position_ids

    def __init__(self, config):
        super().__init__(config)
        self.visual = Qwen3VLVisionModel(config.vision_config)
        self.language_model = Qwen3VLTextModel(config.text_config)
        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.embed_tokens

    def forward(self, input_ids, attention_mask, pixel_values=None, image_grid_thw=None, pixel_values_videos=None,
                video_grid_thw=None, mm_token_type_ids=None, position_ids=None, *, pre_norm=False):
        if (pixel_values is None) == (pixel_values_videos is None):
            raise ValueError("Expected either camera images or video")
        video = pixel_values_videos is not None
        pixels, grid = (pixel_values_videos, video_grid_thw) if video else (pixel_values, image_grid_thw)
        embeddings = self.get_input_embeddings()(input_ids)
        visual, deepstack = self.visual(pixels.to(self.visual.dtype), grid)
        mask = input_ids == (self.config.video_token_id if video else self.config.image_token_id)
        if mask.sum() != visual.size(0):
            raise ValueError("Visual token count differs from merged patch count")
        embeddings = embeddings.masked_scatter(mask.unsqueeze(-1), visual.to(embeddings))
        deltas = None
        if position_ids is None:
            options = {"mm_token_type_ids": mm_token_type_ids} if _V5 else {}
            position_ids, deltas = hf.Qwen3VLModel.get_rope_index(
                self, input_ids, image_grid_thw=image_grid_thw, video_grid_thw=video_grid_thw,
                attention_mask=attention_mask, **options,
            )
            if pre_norm and position_ids.size(0) == 3:
                position_ids = torch.cat((position_ids[:1], position_ids), dim=0)
        hidden = self.language_model(embeddings, attention_mask, position_ids, mask, deepstack, pre_norm=pre_norm)
        return hf.Qwen3VLModelOutputWithPast(last_hidden_state=hidden, rope_deltas=deltas)


class Qwen3VLForConditionalGeneration(hf.Qwen3VLPreTrainedModel):
    """HF checkpoint layout with a training-only logits path. The recipe owns token weighting."""

    config_class = hf.Qwen3VLConfig
    _tied_weights_keys = hf.Qwen3VLForConditionalGeneration._tied_weights_keys

    def __init__(self, config):
        super().__init__(config)
        self.model = Qwen3VLModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids, attention_mask, *, use_cache=False, return_dict=True, **features):
        if use_cache:
            raise ValueError("Qwen3-VL training requires use_cache=False")
        output = self.model(input_ids, attention_mask, **features)
        logits = self.lm_head(output.last_hidden_state)
        result = hf.Qwen3VLCausalLMOutputWithPast(logits=logits, rope_deltas=output.rope_deltas)
        return result if return_dict else result.to_tuple()
