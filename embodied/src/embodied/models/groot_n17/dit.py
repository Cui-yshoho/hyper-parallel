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

"""GR00T N1.7 alternating vision/text diffusion transformer."""

import torch
from diffusers.models.attention import Attention as DiffusersAttention, FeedForward
from diffusers.models.embeddings import Timesteps, TimestepEmbedding
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class AdaptiveNorm(nn.Module):
    """Condition the attention input on the diffusion timestep."""

    def __init__(self, width):
        super().__init__()
        self.linear = nn.Linear(width, 2 * width)
        self.norm = nn.LayerNorm(width, elementwise_affine=False)

    def forward(self, x, time):
        scale, shift = self.linear(F.silu(time)).chunk(2, dim=-1)
        return self.norm(x) * (1 + scale[:, None]) + shift[:, None]


class Attention(DiffusersAttention):
    """DiT self/cross attention with the original Diffusers projections and boolean key mask."""

    def forward(self, hidden_states, encoder_hidden_states=None, attention_mask=None):
        context = hidden_states if encoder_hidden_states is None else encoder_hidden_states
        batch = hidden_states.size(0)
        shape = (batch, -1, self.heads, self.inner_dim // self.heads)
        q = self.to_q(hidden_states).view(shape).transpose(1, 2)
        k = self.to_k(context).view(shape).transpose(1, 2)
        v = self.to_v(context).view(shape).transpose(1, 2)
        mask = None if attention_mask is None else attention_mask[:, None, None, :]
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x.transpose(1, 2).reshape(batch, -1, self.inner_dim).to(q.dtype)
        return self.to_out[1](self.to_out[0](x))


class Block(nn.Module):
    """One residual attention and feed-forward pair, also a recomputation boundary."""

    def __init__(self, config, *, adaptive=False, context_width=None):
        super().__init__()
        heads, dim = config["num_attention_heads"], config["attention_head_dim"]
        width, dropout = heads * dim, config["dropout"]
        self.norm1 = AdaptiveNorm(width) if adaptive else nn.LayerNorm(width)
        self.attn1 = Attention(query_dim=width, heads=heads, dim_head=dim, dropout=dropout,
                               bias=True, cross_attention_dim=context_width)
        self.norm3 = nn.LayerNorm(width, elementwise_affine=not adaptive)
        self.ff = FeedForward(width, dropout=dropout, activation_fn="gelu-approximate",
                              final_dropout=config["final_dropout"])
        self.dropout = nn.Dropout(dropout) if config["final_dropout"] else nn.Identity()

    def forward(self, x, time=None, context=None, mask=None):
        inputs = self.norm1(x) if time is None else self.norm1(x, time)
        attended = self.attn1(inputs, encoder_hidden_states=context, attention_mask=mask)
        x = self.dropout(attended) + x
        return self.ff(self.norm3(x)) + x


def _run(block, recompute, *inputs):
    if recompute and block.training and torch.is_grad_enabled():
        return checkpoint(block, *inputs, use_reentrant=False)
    return block(*inputs)


class VisionLanguageMixer(nn.Module):
    """Apply self-attention to the frozen backbone features."""

    def __init__(self, config):
        super().__init__()
        self.activation_checkpointing = False
        self.transformer_blocks = nn.ModuleList(Block(config) for _ in range(config["num_layers"]))

    def forward(self, x):
        for block in self.transformer_blocks:
            x = _run(block, self.activation_checkpointing, x)
        return x


class TimeEncoder(nn.Module):
    """Encode integer diffusion buckets with the N1.7 checkpoint frequencies."""

    def __init__(self, width):
        super().__init__()
        self.time_proj = Timesteps(256, flip_sin_to_cos=True, downscale_freq_shift=1)
        self.timestep_embedder = TimestepEmbedding(256, width)

    def forward(self, buckets):
        return self.timestep_embedder(self.time_proj(buckets).to(self.timestep_embedder.linear_1.weight.dtype))


class ActionDiT(nn.Module):
    """Interleave text cross-attention, self-attention and image cross-attention."""

    def __init__(self, config, context_width):
        super().__init__()
        if not config["interleave_self_attention"] or config["norm_type"] != "ada_norm":
            raise ValueError("Expected GR00T N1.7 alternating DiT with adaptive normalization")
        width = config["num_attention_heads"] * config["attention_head_dim"]
        self.timestep_encoder = TimeEncoder(width)
        self.activation_checkpointing = False
        self.transformer_blocks = nn.ModuleList(
            Block(config, adaptive=True, context_width=None if i % 2 else context_width)
            for i in range(config["num_layers"])
        )
        self.norm_out = nn.LayerNorm(width, eps=1e-6, elementwise_affine=False)
        self.proj_out_1 = nn.Linear(width, 2 * width)
        self.proj_out_2 = nn.Linear(width, config["output_dim"])

    def forward(self, x, buckets, context, image, valid):
        time = self.timestep_encoder(buckets)
        text_mask, image_mask = ~image & valid, image & valid
        x, context = x.contiguous(), context.contiguous()
        for index, block in enumerate(self.transformer_blocks):
            if index % 2:
                x = _run(block, self.activation_checkpointing, x, time)
            else:
                mask = text_mask if index % 4 == 0 else image_mask
                x = _run(block, self.activation_checkpointing, x, time, context, mask)
        shift, scale = self.proj_out_1(F.silu(time)).chunk(2, dim=-1)
        return self.proj_out_2(self.norm_out(x) * (1 + scale[:, None]) + shift[:, None])
