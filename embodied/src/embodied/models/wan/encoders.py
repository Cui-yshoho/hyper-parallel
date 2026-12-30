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

"""Frozen Wan2.2 encoders. Weight layout and normalization follow FastWAM (see ../fastwam/LICENSE.FastWAM)."""

import html
import math
from pathlib import Path

import torch
from torch import nn
from transformers import AutoTokenizer


MEAN = [
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799,  0.0174,  0.1838,  0.1557,
    -0.1382,  0.0542,  0.2813,  0.0891,  0.1570, -0.0098,  0.0375, -0.1825,
    -0.2246, -0.1207, -0.0698,  0.5109,  0.2665, -0.2108, -0.2158,  0.2502,
    -0.2055, -0.0322,  0.1109,  0.1567, -0.0729,  0.0899, -0.2799, -0.1230,
    -0.0313, -0.1649,  0.0117,  0.0723, -0.2839, -0.2083, -0.0520,  0.3748,
    0.0152,  0.1957,  0.1433, -0.2944,  0.3573, -0.0548, -0.1681, -0.0667
]
STD = [
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
    0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
    0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
    0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
    0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744
]


def vae_key(key: str) -> str:
    """Translate Wan2.2 residual blocks, including its nested up/downsamplers."""
    parts = key.split(".")
    if parts[0] in ("conv1", "conv2"):
        return ("quant_conv." if parts[0] == "conv1" else "post_quant_conv.") + parts[1]
    key = key.replace(".conv1.", ".conv_in.").replace(".head.0.", ".norm_out.").replace(".head.2.", ".conv_out.")
    for direction, index in (("down", 2), ("up", 3)):
        branch = f".{direction}samples."
        if branch in key:
            key = key.replace(branch, f".{direction}_blocks.", 1)
            key = key.replace(branch + str(index) + ".", f".{direction}sampler.").replace(branch, ".resnets.")
    for i, name in enumerate(("resnets.0", "attentions.0", "resnets.1")):
        key = key.replace(f".middle.{i}.", f".mid_block.{name}.")
    for i, name in ((0, "norm1"), (2, "conv1"), (3, "norm2"), (6, "conv2")):
        key = key.replace(f".residual.{i}.", f".{name}.")
    return key.replace(".shortcut.", ".conv_shortcut.")


def build_vae():
    """Keep the full frozen VAE for strict snapshot validation and use its encoder only."""
    from diffusers import AutoencoderKLWan

    with torch.device("meta"):
        model = AutoencoderKLWan(base_dim=160, decoder_base_dim=256, z_dim=48, patch_size=2,
                                 is_residual=True, in_channels=12, out_channels=12, scale_factor_spatial=16,
                                 latents_mean=MEAN, latents_std=STD)
    return model


def load_vae(root: Path):
    """Strictly bind the original Wan2.2 state to the Diffusers VAE."""
    model = build_vae()
    state = torch.load(root / "Wan2.2_VAE.pth", map_location="cpu", weights_only=True, mmap=True)
    state = state.get("model_state", state)
    names = {vae_key(k): k for k in state}
    if len(names) != len(state):
        raise ValueError("Duplicate Wan2.2 VAE key")
    model.load_state_dict({k: state[v] for k, v in names.items()}, strict=True, assign=True)
    return model, names


class Norm(nn.Module):
    """UMT5 normalizes in FP32 before multiplying the low-precision weights."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(4096))

    def forward(self, x):
        y = x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)
        return self.weight * y.to(self.weight.dtype)


class TextBlock(nn.Module):
    """One frozen UMT5-XXL block, with per-layer relative position bias."""

    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = Norm(), Norm()
        self.attn = nn.ModuleDict({name: nn.Linear(4096, 4096, bias=False) for name in ("q", "k", "v", "o")})
        self.ffn = nn.ModuleDict(dict(gate=nn.Sequential(nn.Linear(4096, 10240, bias=False)),
                                      fc1=nn.Linear(4096, 10240, bias=False), fc2=nn.Linear(10240, 4096, bias=False)))
        self.pos_embedding = nn.ModuleDict(dict(embedding=nn.Embedding(32, 64)))

    def forward(self, x, mask, buckets):
        y = self.norm1(x)
        q, k, v = (self.attn[name](y).unflatten(-1, (64, 64)) for name in ("q", "k", "v"))
        bias = self.pos_embedding.embedding(buckets).permute(2, 0, 1).expand(len(x), -1, -1, -1).contiguous()
        bias.masked_fill_(~mask[:, None, None, :], torch.finfo(x.dtype).min)
        scores = torch.einsum("binc,bjnc->bnij", q, k) + bias
        attn = torch.einsum("bnij,bjnc->binc", scores.float().softmax(-1).to(x.dtype), v)
        x = x + self.attn.o(attn.flatten(2))
        y = self.norm2(x)
        gate = self.ffn.gate(y)
        # Wan evaluates tanh GELU as separate BF16 operations.
        gate = 0.5 * gate * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (gate + 0.044715 * gate.pow(3.0))))
        return x + self.ffn.fc2(self.ffn.fc1(y) * gate)


class TextEncoder(nn.Module):
    """Load the Wan text checkpoint without allocating randomly initialized weights."""

    def __init__(self, root: Path | None = None):
        super().__init__()
        with torch.device("meta"):
            self.token_embedding = nn.Embedding(256384, 4096)
            self.blocks = nn.ModuleList(TextBlock() for _ in range(24))
            self.norm = Norm()
        if root is None:
            return
        weights = torch.load(root / "models_t5_umt5-xxl-enc-bf16.pth", map_location="cpu", weights_only=True, mmap=True)
        self.load_state_dict(weights, strict=True, assign=True)

    def forward(self, ids, mask):
        axis = torch.arange(ids.shape[1], device=ids.device)
        distance = axis[None] - axis[:, None]
        offset = distance.abs()
        large = 8 + (torch.log(offset.float() / 8) / math.log(16) * 8).long()
        buckets = (distance > 0).long() * 16 + torch.where(offset < 8, offset, large.clamp(max=15))
        x = self.token_embedding(ids)
        for block in self.blocks:
            x = block(x, mask, buckets)
        return self.norm(x)


def tokenizer(root: Path):
    """Use only the supplied local UMT5 vocabulary."""
    return AutoTokenizer.from_pretrained(root / "google/umt5-xxl", local_files_only=True)


def clean(prompt: str) -> str:
    """Normalize whitespace and HTML entities in the LIBERO prompts."""
    return " ".join(html.unescape(html.unescape(prompt)).split())
