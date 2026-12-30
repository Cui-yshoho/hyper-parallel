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


"""OpenWAM-α dual-system LIBERO model, following OpenWAM 74457862."""

from collections import OrderedDict
from types import SimpleNamespace

import torch
from torch import nn
from transformers import AutoTokenizer

from ..wan.dit import Expert, RMSNorm, frequencies, joint_forward
from ..wan.encoders import MEAN, STD, TextEncoder, build_vae, clean
from .flow import JointFlow


def mutual_mask(video, first, actions):
    """Only the clean first frame is isolated. All other tokens attend to both streams."""
    length = video.shape[1] + actions
    mask = torch.ones(length, length, dtype=torch.bool, device=video.device)
    mask[:first, first:] = False
    return mask


class ActionNorm(RMSNorm):
    """Separate casts round each backward contribution to BF16 before addition."""

    def forward(self, x):
        y = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return y.to(x.dtype) * self.weight


class ActionExpert(Expert):
    """Preserve the original action checkpoint layout and optimizer order."""

    def __init__(self, cfg):
        super().__init__(cfg, False, context_norm="context_attn_norm", qk_norm=ActionNorm)
        self.time_embedding = nn.Sequential(OrderedDict(mlp=self.time_embedding))
        self.time_projection = nn.Sequential(OrderedDict(proj=self.time_projection))
        self.action_decoder = self.head
        del self.head

    def decode(self, x):
        return self.action_decoder(x)


class Video(nn.Module):
    """Frozen UMT5 and VAE with a trainable Wan 2.2 video DiT."""

    def __init__(self, cfg, path):
        super().__init__()
        with torch.device("meta"):
            self.dit = Expert(cfg, True)
        self.text_encoder = TextEncoder()
        self.vae = build_vae()
        self.tokenizer = AutoTokenizer.from_pretrained(path / "tokenizer/google/umt5-xxl", local_files_only=True)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, -1, 1, 1, 1), persistent=False)
        self.register_buffer("inv_std", torch.tensor(STD).reciprocal().view(1, -1, 1, 1, 1), persistent=False)

    def encode(self, batch):
        tokens = self.tokenizer([clean(item["prompt"]) for item in batch], return_tensors="pt", max_length=512,
                                padding="max_length", truncation=True, add_special_tokens=True)
        mask = tokens.attention_mask.to(device=self.mean.device, dtype=torch.bool)
        context = self.text_encoder(tokens.input_ids.to(self.mean.device), mask)
        context.masked_fill_(~mask.unsqueeze(-1), 0)
        video = torch.stack([item["video"] for item in batch]).to(self.mean)
        pixels = (video * (2 / 255) - 1).permute(0, 4, 1, 2, 3).contiguous()
        latent = (self.vae.encode(pixels).latent_dist.mode() - self.mean) * self.inv_std
        return dict(input_latents=latent, context=context, seq_lens=mask.sum(1), vace_context=None,
                    fuse_vae_embedding_in_latents=True, num_clean_prefix_frames=0, clip_feature=None, y=None)


class Alpha(JointFlow):
    """Dual experts, discrete time sampling and mutually visible noisy video/action tokens."""

    def __init__(self, cfg, path):
        arch = cfg.architecture
        if (arch.framework, arch.variant, arch.attention_mask_mode, arch.video_attention_mask_mode) != (
                "dual_system", "joint_self_attn", "mutual", "first_frame_causal"):
            raise ValueError("Expected the OpenWAM-α dual-system checkpoint")
        frozen = {name for name in cfg.freeze if name not in {
            "video_backbone.reason1", "video_backbone.image_encoder", "video_backbone.video_encoder"}}
        if frozen != {"video_backbone.vae", "video_backbone.text_encoder"} or not arch.use_proprioception:
            raise ValueError("Expected frozen Wan VAE and text encoder with proprioception enabled")
        super().__init__(cfg.video_backbone.shift_video, cfg.action_backbone.shift_action)
        common = dict(num_heads=24, attn_head_dim=128, num_layers=30, text_dim=4096, freq_dim=256, eps=1e-6)
        video = SimpleNamespace(**common, hidden_dim=3072, ffn_dim=14336, in_dim=48, out_dim=48, patch_size=(1, 2, 2))
        action = SimpleNamespace(**common, hidden_dim=cfg.action_backbone.dim, ffn_dim=cfg.action_backbone.ffn_dim,
                                 action_dim=arch.action_dim)
        self.video_backbone = Video(video, path)
        with torch.device("meta"):
            self.action_backbone = ActionExpert(action)
            self.proprio_encoder = nn.Linear(arch.state_dim, video.text_dim)
        self.video_backbone.scheduler = self.video_scheduler
        self.action_backbone.scheduler = self.action_scheduler
        self.axes = tuple(frequencies(d) for d in (44, 42, 42))
        self.positions = frequencies(128)

    def forward(self, video, actions, vt, at, *, context, seq_lens, proprio, proprio_mask,
                use_gradient_checkpointing, **kwargs):
        valid = proprio_mask.any(-1)
        token = self.proprio_encoder(proprio).unsqueeze(1) * valid.unsqueeze(-1).to(context)
        mask = torch.arange(context.size(1), device=context.device)[None] < seq_lens[:, None]
        context = torch.cat((context, token), 1)
        mask = torch.cat((mask, valid), 1)
        return joint_forward(self.video_backbone.dit, self.action_backbone, self.axes, self.positions,
                             mutual_mask, video, actions, vt, at, context, mask, recompute=use_gradient_checkpointing)
