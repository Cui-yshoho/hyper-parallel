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

"""Shared Wan attention and expert blocks (see ../fastwam/LICENSE.FastWAM)."""

import math

import torch
from torch.utils.checkpoint import checkpoint
from einops import rearrange
from torch import nn
from torch.nn import functional as F

from .rotary import Rotation, split_frequencies


def rotary(tables, f: int, h: int, w: int):
    """Concatenate real/imaginary pairs on Ascend, which lacks complex cat."""
    axes = []
    for axis, (table, size) in enumerate(zip(tables, (f, h, w))):
        shape = [1, 1, 1, -1, 2]
        shape[axis] = size
        axes.append(torch.view_as_real(table[:size]).reshape(shape).expand(f, h, w, -1, 2))
    return torch.view_as_complex(torch.cat(axes, dim=-2).reshape(f * h * w, 1, -1, 2))


def frequencies(dim: int):
    """Construct the high-precision rotary table on the host."""
    rates = 1.0 / (10000.0 ** (torch.arange(0, dim, 2).double() / dim))
    phase = torch.outer(torch.arange(1024), rates)
    return torch.polar(torch.ones_like(phase), phase)


def _rotation_table(freqs, x):
    if x.device.type == "npu" and x.dtype == torch.bfloat16:
        return split_frequencies(freqs, x.device)
    return freqs.to(x.device)


def rotate(x, freqs, heads):
    if isinstance(freqs, tuple):
        return Rotation.apply(x, *freqs, heads)
    pairs = x.double().reshape(*x.shape[:2], heads, -1, 2)
    return torch.view_as_real(torch.view_as_complex(pairs) * freqs).flatten(2).to(x.dtype)


def attention(q, k, v, heads, mask):
    q, k, v = (x.unflatten(-1, (heads, -1)).transpose(1, 2) for x in (q, k, v))
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).flatten(2)


class RMSNorm(nn.Module):
    """Normalize the full projection before splitting attention heads."""

    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dim))
        self.eps = eps

    def forward(self, x):
        y = x.float()
        return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


class Attention(nn.Module):
    def __init__(self, dim, width, eps, norm):
        super().__init__()
        self.q, self.k, self.v = (nn.Linear(dim, width) for _ in range(3))
        self.o = nn.Linear(width, dim)
        self.norm_q, self.norm_k = norm(width, eps), norm(width, eps)

    def project(self, x, context):
        return self.norm_q(self.q(x)), self.norm_k(self.k(context)), self.v(context)


class Block(nn.Module):
    """Each expert has its own residual and cross attention around the shared SDPA."""

    def __init__(self, dim, cfg, context_norm, qk_norm):
        super().__init__()
        self.heads = cfg.num_heads
        width = self.heads * cfg.attn_head_dim
        self.self_attn = Attention(dim, width, cfg.eps, qk_norm)
        self.cross_attn = Attention(dim, width, cfg.eps, qk_norm)
        self.norm1 = nn.LayerNorm(dim, eps=cfg.eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, eps=cfg.eps, elementwise_affine=False)
        self.context_norm = context_norm
        self.add_module(context_norm, nn.LayerNorm(dim, eps=cfg.eps))
        self.ffn = nn.Sequential(nn.Linear(dim, cfg.ffn_dim), nn.GELU(approximate="tanh"), nn.Linear(cfg.ffn_dim, dim))
        self.modulation = nn.Parameter(torch.empty(1, 6, dim))

    def prepare(self, x, mod, freqs):
        parts = (self.modulation + mod).chunk(6, dim=-2)
        if mod.ndim == 4:
            parts = tuple(p.squeeze(2) for p in parts)
        shift, scale, *post = parts
        y = self.norm1(x) * (1 + scale) + shift
        q, k, v = self.self_attn.project(y, y)
        return (rotate(q, freqs, self.heads), rotate(k, freqs, self.heads), v), post

    def finish(self, x, mixed, post, context, mask):
        gate, shift, scale, ffn_gate = post
        x = x + gate * self.self_attn.o(mixed)
        qkv = self.cross_attn.project(getattr(self, self.context_norm)(x), context)
        x = x + self.cross_attn.o(attention(*qkv, self.heads, mask))
        return x + ffn_gate * self.ffn(self.norm2(x) * (1 + scale) + shift)


class VideoHead(nn.Module):
    def __init__(self, dim, cfg):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=cfg.eps, elementwise_affine=False)
        self.head = nn.Linear(dim, cfg.out_dim * math.prod(cfg.patch_size))
        self.modulation = nn.Parameter(torch.empty(1, 2, dim))

    def forward(self, x, t):
        shift, scale = (self.modulation.unsqueeze(0) + t.unsqueeze(2)).chunk(2, dim=2)
        return self.head(self.norm(x) * (1 + scale.squeeze(2)) + shift.squeeze(2))


class Expert(nn.Module):
    def __init__(self, cfg, video, *, context_norm="norm3", qk_norm=RMSNorm):
        super().__init__()
        dim = cfg.hidden_dim
        self.freq_dim = cfg.freq_dim
        if video:
            patch = tuple(cfg.patch_size)
            self.patch_embedding = nn.Conv3d(cfg.in_dim, dim, patch, stride=patch)
        else:
            self.action_encoder = nn.Linear(cfg.action_dim, dim)
        self.text_embedding = nn.Sequential(nn.Linear(cfg.text_dim, dim), nn.GELU(approximate="tanh"),
                                            nn.Linear(dim, dim))
        self.time_embedding = nn.Sequential(nn.Linear(cfg.freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList(Block(dim, cfg, context_norm, qk_norm) for _ in range(cfg.num_layers))
        self.head = VideoHead(dim, cfg) if video else nn.Linear(dim, cfg.action_dim)

    def decode(self, x):
        return self.head(x)

    def condition(self, steps, context, mask, length):
        half = self.freq_dim // 2
        bands = torch.pow(10000, -torch.arange(half, dtype=torch.float64, device=steps.device).div(half))
        angles = torch.outer(steps.flatten().double(), bands)
        t = self.time_embedding(torch.cat((angles.cos(), angles.sin()), dim=1).to(steps.dtype))
        t = t.view(*steps.shape, -1)
        return (t, self.time_projection(t).unflatten(-1, (6, -1)), self.text_embedding(context),
                mask.unsqueeze(1).expand(-1, length, -1).unsqueeze(1))


def joint_layer(vb, ab, x, y, video, action, mask):
    vm, vf, vc, vi = video
    vqkv, vp = vb.prepare(x, vm, vf)
    if action is None:
        return vb.finish(x, attention(*vqkv, vb.heads, mask), vp, vc, vi), None
    am, af, ac, ai = action
    aqkv, ap = ab.prepare(y, am, af)
    qkv = [torch.cat(pair, 1) for pair in zip(vqkv, aqkv)]
    mixed = attention(*qkv, vb.heads, mask)
    return (vb.finish(x, mixed[:, :x.shape[1]], vp, vc, vi),
            ab.finish(y, mixed[:, x.shape[1]:], ap, ac, ai))


def joint_forward(vid, act, axes, positions, mask_fn, video, actions, vt, at, context, mask, *, recompute=False):
    """Exchange information through the recipe's attention mask at each expert layer."""
    patches = vid.patch_embedding(video)
    _, _, f, h, w = patches.shape
    x = patches.flatten(2).transpose(1, 2).contiguous()
    steps = vt[:, None].expand(-1, x.shape[1]).clone()
    steps[:, :h * w] = 0
    t, vm, vc, vi = vid.condition(steps, context, mask, x.shape[1])
    # Keep complex tables out of dtype casts and move them with a reloaded policy.
    vf = _rotation_table(rotary(axes, f, h, w), x)
    y = action = None
    if actions is not None:
        y = act.action_encoder(actions)
        _, am, ac, ai = act.condition(at, context, mask, y.shape[1])
        af = _rotation_table(positions[:y.shape[1]].unsqueeze(1), y)
        action = (am, af, ac, ai)
    joint = mask_fn(x, h * w, 0 if y is None else y.shape[1])
    for vb, ab in zip(vid.blocks, act.blocks, strict=True):
        args = (vb, ab, x, y, (vm, vf, vc, vi), action, joint)
        if recompute and torch.is_grad_enabled():
            x, y = checkpoint(joint_layer, *args, use_reentrant=False)
        else:
            x, y = joint_layer(*args)
    prediction = rearrange(vid.head(x, t), "b (f h w) (i j c) -> b c f (h i) (w j)", f=f, h=h, w=w, i=2, j=2)
    return prediction, None if y is None else act.decode(y)
