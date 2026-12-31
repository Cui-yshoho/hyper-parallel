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

"""Cosmos3-Edge joint video/action training, following OpenWAM 74457862."""

import math
import os
from pathlib import Path

import torch
from einops import rearrange
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..cosmos3_generator_edge.model import generation_parameter
from ..openwam_alpha.flow import JointFlow


def prompt_ids(tokenizer, prompt):
    """Use the 9-frame, 24 FPS video template and keep the generation suffix intact."""
    text = f"{prompt.rstrip('.')}. The video is {9 / 24:.1f} seconds long and is of 24 FPS."
    text += " This video is of 384x320 resolution."

    def tokenize(content):
        return tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=True,
                                             add_generation_prompt=True, return_dict=False)

    ids = tokenize(text)
    if len(ids) > 510:
        suffix = 0
        for a, b in zip(reversed(ids), reversed(tokenize(""))):
            if a != b:
                break
            suffix += 1
        ids = ids[:510 - suffix] + ids[len(ids) - suffix:]
    return ids + [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|vision_start|>")]


def rotate(x, rope):
    left, right = x.chunk(2, dim=-1)
    cos, sin = rope
    return x * cos.unsqueeze(2) + torch.cat((-right, left), -1) * sin.unsqueeze(2)


def attend(q, k, v, mask, rope):
    q = rotate(q, rope).transpose(1, 2)
    out = F.scaled_dot_product_attention(q, k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask,
                                         is_causal=mask is None, enable_gqa=True)
    return out.transpose(1, 2).flatten(2)


def understand(net, ids, valid):
    """Compute the frozen text stream once and retain its per-layer keys and values."""
    x = net.embed_tokens(ids)
    n = ids.size(1)
    pos = torch.arange(n, dtype=torch.float32, device=x.device).expand(3, 1, -1)
    rope = net.rotary_emb(pos, device=x.device, dtype=x.dtype)
    mask = None
    if valid is not None:
        mask = torch.ones(n, n, dtype=torch.bool, device=x.device).tril() & valid[:, None, None, :]
    cache = []
    for layer in net.layers:
        a = layer.self_attn
        h = layer.input_layernorm(x)
        q = a.norm_q(a.to_q(h).unflatten(-1, (-1, a.head_dim)))
        k = a.norm_k(a.to_k(h).unflatten(-1, (-1, a.head_dim)))
        v = a.to_v(h).unflatten(-1, (-1, a.head_dim))
        cache.append((rotate(a.k_norm_und_for_gen(k), rope), v))
        x = x + a.to_out(attend(q, rotate(k, rope), v, mask, rope))
        x = x + layer.mlp(layer.post_attention_layernorm(x))
    return net.norm(x), cache


def generate_layer(layer, x, cache, mask, rope):
    a = layer.self_attn
    h = layer.input_layernorm_moe_gen(x)
    q = a.norm_added_q(a.add_q_proj(h).unflatten(-1, (-1, a.head_dim)))
    k = a.norm_added_k(a.add_k_proj(h).unflatten(-1, (-1, a.head_dim)))
    v = a.add_v_proj(h).unflatten(-1, (-1, a.head_dim))
    k = torch.cat((cache[0], rotate(k, rope)), 1)
    v = torch.cat((cache[1], v), 1)
    x = x + a.to_add_out(attend(q, k, v, mask, rope))
    return x + layer.mlp_moe_gen(layer.post_attention_layernorm_moe_gen(x))


class WanNorm(nn.Module):
    """Reproduce the frozen OpenWAM Diffusers 0.37 VAE normalization in input dtype."""

    def __init__(self, layer):
        super().__init__()
        self.gamma, self.bias = layer.gamma, layer.bias
        self.axis = 1 if layer.channel_first else -1
        self.scale = layer.scale

    def forward(self, x):
        return F.normalize(x, dim=self.axis) * self.scale * self.gamma + self.bias


class Video(nn.Module):
    """Load the local Edge transformer with Diffusers' VAE and the checkpoint tokenizer."""

    def __init__(self, path, *, reload=False):
        super().__init__()
        from diffusers import AutoencoderKLWan
        from diffusers.models.autoencoders.autoencoder_kl_wan import WanRMS_norm
        from transformers import PreTrainedTokenizerFast

        from ..modeling_cosmos3 import Cosmos3OmniTransformer

        def component(cls, key):
            if reload:
                from accelerate import init_empty_weights

                # Older exports stored only the tokenizer and weights. Read the base
                # geometry locally when loading those historical snapshots.
                source = path / key
                if not (source / "config.json").is_file() and os.environ.get("ASSET_ROOT"):
                    source = Path(os.environ["ASSET_ROOT"]) / "hf_weights/Cosmos3-Edge" / key
                with init_empty_weights():
                    return cls.from_config(cls.load_config(source))
            return cls.from_pretrained(path / key, local_files_only=True, torch_dtype=torch.bfloat16)

        self.dit = component(Cosmos3OmniTransformer, "transformer")
        self.dit.lm_head = None
        self.vae = component(AutoencoderKLWan, "vae").requires_grad_(False)
        for name, layer in list(self.vae.named_modules()):
            if isinstance(layer, WanRMS_norm):
                self.vae.set_submodule(name, WanNorm(layer))
        self.tokenizer = PreTrainedTokenizerFast.from_pretrained(path / "text_tokenizer", local_files_only=True)
        for name, p in self.dit.named_parameters():
            p.requires_grad_(generation_parameter(name) and ".k_norm_und_for_gen." not in name)
        config = self.dit.config
        if (config.hidden_size, config.latent_patch_size, config.base_fps) != (2048, 2, 24):
            raise ValueError("Expected Cosmos3-Edge 24 FPS video backbone")
        rates = torch.arange(0, config.head_dim, 2).float() / config.head_dim
        self.dit.rotary_emb.inv_freq = 1.0 / (config.rope_theta ** rates)

    def encode(self, batch):
        frames = torch.stack([item["video"] for item in batch]).float() / 127.5 - 1
        pixels = frames.permute(0, 4, 1, 2, 3).contiguous().to(next(self.vae.parameters()))
        raw = self.vae.encode(pixels).latent_dist.mode()

        def stats(values):
            return torch.tensor(values, dtype=torch.float32, device=raw.device).view(1, -1, 1, 1, 1)

        latents = ((raw.float() - stats(self.vae.config.latents_mean)) / stats(self.vae.config.latents_std)).to(raw)
        rows = [torch.tensor(prompt_ids(self.tokenizer, item["prompt"])) for item in batch]
        lengths = torch.tensor([len(r) for r in rows])
        ids = nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=self.tokenizer.pad_token_id)
        valid = None
        if lengths.min() != lengths.max():
            valid = (torch.arange(ids.size(1)) < lengths[:, None]).to(raw.device)
        context, kv = understand(self.dit, ids.to(raw.device), valid)
        # The LIBERO input rate matches the Edge base rate, so one latent frame advances time by one.
        t, h, w = latents.shape[2:]
        axes = torch.meshgrid(torch.arange(t), torch.arange(h // 2), torch.arange(w // 2), indexing="ij")
        pos = torch.stack(axes).float().reshape(3, 1, -1)
        pos[0] += ids.size(1) + self.dit.config.unified_3d_mrope_temporal_modality_margin
        return dict(input_latents=latents, context=context, und_mask=valid, seq_lens=lengths.to(raw.device),
                    und_kv=kv, vision_positions=pos, num_clean_prefix_frames=1)


class ActionInput(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.W1 = nn.Linear(80, dim)
        self.W2 = nn.Linear(2 * dim, dim)
        self.W3 = nn.Linear(dim, dim)

    def forward(self, actions, step):
        x = self.W1(actions)
        half = x.size(-1) // 2
        exponent = -torch.arange(half, dtype=torch.float32, device=x.device) * (math.log(10000.) / half)
        phase = step.float()[:, None, None].expand(-1, x.size(1), 1) * exponent.exp()
        time = torch.cat((phase.sin(), phase.cos()), -1).to(x)
        return self.W3(F.silu(self.W2(torch.cat((x, time), -1))))


class Action(nn.Module):
    """Parameter order and names also define the OpenWAM optimizer and export layout."""

    def __init__(self, dim):
        super().__init__()
        self.input_proj = ActionInput(dim)
        self.state_encoder = nn.Module()
        self.state_encoder.proj = nn.Sequential(nn.LayerNorm(80), nn.Linear(80, dim), nn.GELU(approximate="tanh"),
                                                nn.Linear(dim, dim))
        self.action_output_head = nn.Module()
        self.action_output_head.layer1 = nn.Linear(dim, 1024)
        self.action_output_head.layer2 = nn.Linear(1024, 80)
        for layer in self.action_output_head.children():
            nn.init.normal_(layer.weight, std=0.02)
            nn.init.zeros_(layer.bias)

    def decode(self, tail):
        head = self.action_output_head
        return head.layer2(F.relu(head.layer1(tail)))


def joint_mask(tokens, text_len, valid, first):
    """First-frame queries cannot see noisy tokens. State can only read itself and text."""
    b, n, _ = tokens.shape
    mask = torch.ones(b, 1, n, text_len + n, dtype=torch.bool, device=tokens.device)
    if valid is not None:
        mask[:, :, :, :text_len] = valid[:, None, None, :]
    mask[:, :, :first, text_len + first:-1] = False
    mask[:, :, -1, text_len:-1] = False
    return mask


class Edge(JointFlow):
    def __init__(self, path, *, reload=False):
        super().__init__(5., 5.)
        self.video_scheduler.weights.fill_(1.)
        self.video_backbone = Video(path, reload=reload)
        self.action_backbone = Action(self.video_backbone.dit.config.hidden_size)
        self.video_backbone.scheduler = self.video_scheduler
        self.action_backbone.scheduler = self.action_scheduler

    def forward(self, video, actions, vt, at, *, proprio, vision_positions, und_mask, und_kv,
                use_gradient_checkpointing, **kwargs):
        net = self.video_backbone.dit
        action = self.action_backbone
        b, _, t, h, w = video.shape
        patches = rearrange(video, "b c t (h p) (w q) -> b (t h w) (p q c)", p=2, q=2)
        x = net.proj_in(patches)
        n = x.size(1)

        def time(step, length):
            ts = step[:, None].expand(b, length).reshape(-1).float() * net.config.timestep_scale
            return net.time_embedder(net.time_proj(ts).float()).to(x).view(b, length, -1)

        frames = x.view(b, t, n // t, -1)
        noisy = torch.arange(1, t, device=x.device)
        frames[:, noisy] = frames[:, noisy] + time(vt, t - 1).unsqueeze(2)
        parts = [frames.flatten(1, 2)]
        if actions is not None:
            parts.append(action.input_proj(actions, at) + time(at, actions.size(1)))
        state = action.state_encoder.proj(proprio).unsqueeze(1)
        parts.append(state + time(vt if at is None else at, 1))
        x = torch.cat(parts, dim=1)
        cos, sin = net.rotary_emb(vision_positions.to(x.device), device=x.device, dtype=x.dtype)
        tail = (0, 0, 0, x.size(1) - n)
        rope = (F.pad(cos.expand(b, -1, -1), tail, value=1.), F.pad(sin.expand(b, -1, -1), tail))
        mask = joint_mask(x, und_kv[0][0].size(1), und_mask, n // t)
        for layer, cache in zip(net.layers, und_kv, strict=True):
            if use_gradient_checkpointing and torch.is_grad_enabled():
                x = checkpoint(generate_layer, layer, x, cache, mask, rope, use_reentrant=False)
            else:
                x = generate_layer(layer, x, cache, mask, rope)
        out = net.proj_out(net.norm_moe_gen(x[:, :n]))
        video = rearrange(out, "b (t h w) (p q c) -> b c t (h p) (w q)", h=h // 2, w=w // 2, p=2, q=2)
        return video, None if actions is None else action.decode(x[:, n:-1])
