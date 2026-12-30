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

"""Cosmos3-Nano dense text and generation experts for one DROID window per rank."""

import hashlib
import math

import torch
from torch import nn
from torch.nn import functional as F


def frequency_signature(net):
    """Fingerprint the two nonpersistent FP32 buffers missing from the native DCP state."""
    result = {}
    for name, value in net.named_buffers():
        key = name.rsplit(".", 1)[-1]
        if key not in ("inv_freq", "_timestep_frequencies"):
            continue
        vector = value.detach().cpu()
        if (key in result or vector.dtype != torch.float32 or vector.ndim != 1 or not vector.numel()
                or not torch.isfinite(vector).all() or not (vector > 0).all() or vector[0] != 1):
            raise ValueError(f"Invalid Nano frequency buffer {name}")
        result[key] = hashlib.sha256(vector.numpy().tobytes()).hexdigest()
    if len(result) != 2:
        raise ValueError("Expected both rotary and diffusion timestep frequencies")
    return result


class Norm(nn.Module):
    """Qwen3-VL rounds the normalized value before the affine multiplication."""

    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        y = x.float()
        return self.weight * (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6)).to(x.dtype)


def rotary(positions, inv_freq, dtype):
    """Interleave Qwen3 temporal, height and width frequencies in groups of three."""
    angles = (inv_freq[None, :, None].expand(3, -1, -1) @ positions[:, None].float()).transpose(-1, -2)
    phases = angles[0].clone()
    for axis in (1, 2):
        phases[:, axis:60:3] = angles[axis, :, axis:60:3]
    phases = phases.repeat(1, 2).unsqueeze(1)
    return phases.cos().to(dtype), phases.sin().to(dtype)


def rotate(x, positions):
    cosine, sine = positions
    first, second = x.chunk(2, dim=-1)
    return x * cosine + torch.cat((-second, first), dim=-1) * sine


def attend(query, key, value, causal=False):
    """Use one packed sample, with causal text and full attention for the generated sequence."""
    if query.device.type == "npu":
        import torch_npu

        mask = torch.ones(query.size(0), key.size(0), device=query.device, dtype=torch.bool).triu_(1) if causal else None
        output = torch_npu.npu_fusion_attention(
            query[None].contiguous(), key[None].contiguous(), value[None].contiguous(), query.size(1),
            "BSND", atten_mask=mask, scale=query.size(-1) ** -0.5, keep_prob=1.,
        )[0][0]
    else:
        output = F.scaled_dot_product_attention(query.transpose(0, 1), key.transpose(0, 1), value.transpose(0, 1),
                                                is_causal=causal, enable_gqa=True).transpose(0, 1)
    return output.flatten(1)


class Attention(nn.Module):
    """Keep the two projection sets under their original DCP keys."""

    def __init__(self, width=4096, head=128):
        super().__init__()
        self.head = head
        for suffix in ("", "_moe_gen"):
            for key in ("q", "k"):
                setattr(self, key + "_norm" + suffix, Norm(head))
            for key in ("q", "k", "v", "o"):
                out = width if key in ("q", "o") else width // 4
                setattr(self, key + "_proj" + suffix, nn.Linear(width, out, bias=False))

    def project(self, x, suffix, pos):
        def heads(key):
            return getattr(self, key + "_proj" + suffix)(x).view(len(x), -1, self.head)

        q = getattr(self, "q_norm" + suffix)(heads("q"))
        k = getattr(self, "k_norm" + suffix)(heads("k"))
        return rotate(q, pos), rotate(k, pos), heads("v")

    def forward(self, text, gen, positions):
        q, k, v = self.project(text, "", positions[0])
        u, a, b = self.project(gen, "_moe_gen", positions[1])
        # Each stream carries a one-token padding segment for projection alignment.
        # Keep the padding outside the two attention spans.
        text = self.o_proj(F.pad(attend(q[:-1], k[:-1], v[:-1], causal=True), (0, 0, 0, 1)))
        keys = torch.cat((k[:-1], a[:-1]))
        values = torch.cat((v[:-1], b[:-1]))
        gen = self.o_proj_moe_gen(F.pad(attend(u[:-1], keys, values), (0, 0, 0, 1)))
        return text, gen


class MLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gate_proj = nn.Linear(width, width * 3, bias=False)
        self.up_proj = nn.Linear(width, width * 3, bias=False)
        self.down_proj = nn.Linear(width * 3, width, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, width=4096, head=128):
        super().__init__()
        self.self_attn = Attention(width, head)
        self.mlp, self.mlp_moe_gen = MLP(width), MLP(width)
        self.input_layernorm = Norm(width)
        self.input_layernorm_moe_gen = Norm(width)
        self.post_attention_layernorm = Norm(width)
        self.post_attention_layernorm_moe_gen = Norm(width)

    def forward(self, text, gen, positions):
        a, b = self.self_attn(self.input_layernorm(text), self.input_layernorm_moe_gen(gen), positions)
        text, gen = text + a, gen + b
        return (text + self.mlp(self.post_attention_layernorm(text)),
                gen + self.mlp_moe_gen(self.post_attention_layernorm_moe_gen(gen)))


class DomainLinear(nn.Module):
    """Each DROID token uses the domain-8 projection stored as a flattened matrix."""

    def __init__(self, inputs, outputs):
        super().__init__()
        self.fc = nn.Embedding(32, inputs * outputs)
        self.bias = nn.Embedding(32, outputs)

    def forward(self, x):
        domain = torch.full((len(x),), 8, device=x.device, dtype=torch.long)
        if x.device.type == "cpu":
            return x @ self.fc.weight[8].view(x.size(-1), -1) + self.bias.weight[8]
        # Preserve grouped_mm's backward reduction order for the shared domain weights.
        order = torch.argsort(domain)
        offsets = (torch.arange(32, device=x.device) >= 8).int() * len(x)
        matrices = self.fc.weight.view(32, x.size(-1), -1)
        values = F.grouped_mm(x.index_select(0, order), matrices, offs=offsets)
        return torch.empty_like(values).index_copy_(0, order, values) + self.bias.weight.index_select(0, domain)


class Time(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(256, 4096), nn.SiLU(), nn.Linear(4096, 4096))

    def forward(self, t):
        angles = t.view(-1, 1) * self._timestep_frequencies
        x = torch.cat((angles.cos(), angles.sin()), dim=1)
        for module in self.mlp:
            if isinstance(module, nn.Linear):
                x = F.linear(x, module.weight.float(), module.bias.float())
            else:
                x = module(x)
        return x


def patchify(x):
    """Arrange each 2 × 2 patch in pixel-major order."""
    c, t, h, w = x.shape
    return x.view(c, t, h // 2, 2, w // 2, 2).permute(1, 2, 4, 3, 5, 0).reshape(-1, 4 * c)


def unpatchify(x, h, w):
    return x.view(-1, h // 2, w // 2, 2, 2, 48).permute(5, 0, 1, 3, 2, 4).reshape(48, -1, h, w)


class Nano(nn.Module):
    """The DROID objective uses the text embeddings and decoder, without the VLM image or LM heads."""

    def __init__(self):
        super().__init__()
        self.action_modality_embed = nn.Parameter(torch.empty(4096))
        self.language_model = nn.Module()
        self.language_model.model = core = nn.Module()
        core.embed_tokens = nn.Embedding(151936, 4096)
        core.layers = nn.ModuleList(Block() for _ in range(36))
        core.norm_moe_gen = Norm(4096)
        self.time_embedder = Time()
        self.vae2llm = nn.Linear(192, 4096)
        self.llm2vae = nn.Linear(4096, 192)
        self.action2llm = DomainLinear(64, 4096)
        self.llm2action = DomainLinear(4096, 64)
        for key, param in self.named_parameters():
            param.requires_grad_(not key.startswith("language_model.") or "_moe_gen." in key)

    def initialize(self, device):
        """Materialize frequencies and the new action parameters after sharding on meta."""
        freq = torch.exp(-math.log(10000) * torch.arange(128, dtype=torch.float32) / 128)
        inv = 1. / (5000000 ** (torch.arange(0, 128, 2, device=device).float() / 128))
        self.register_buffer("inv_freq", inv.to(device), persistent=False)
        self.time_embedder.register_buffer("_timestep_frequencies", freq.to(device), persistent=False)
        # Match the initialization order of the base recipe before DCP restores the shared layers.
        for module in (self.time_embedder.mlp[0], self.time_embedder.mlp[2], self.vae2llm, self.llm2vae):
            std = 1. / math.sqrt(module.in_features)
            nn.init.trunc_normal_(module.weight, std=std, a=-3 * std, b=3 * std)
            nn.init.zeros_(module.bias)
        for layer, width in ((self.action2llm, 64), (self.llm2action, 4096)):
            std = 1. / math.sqrt(width)
            nn.init.trunc_normal_(layer.fc.weight, std=std, a=-3 * std, b=3 * std)
            nn.init.zeros_(layer.bias.weight)
        nn.init.trunc_normal_(self.action_modality_embed, std=std, a=-3 * std, b=3 * std)

    def shard(self, mesh):
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

        policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16,
                                      cast_forward_inputs=False)
        layers = self.language_model.model.layers
        for index, layer in enumerate(layers):
            layers[index] = checkpoint_wrapper(layer)
            fully_shard(layers[index], mesh=mesh, mp_policy=policy)
        fully_shard(self, mesh=mesh, mp_policy=policy, reshard_after_forward=False)
        self.to_empty(device=torch.device(mesh.device_type))
        self.initialize(torch.device(mesh.device_type))

    def forward(self, batch):
        tokens, vision, action, level, video_target, action_target = batch
        core = self.language_model.model
        text = core.embed_tokens(tokens)
        video = self.vae2llm(patchify(F.pad(vision, (0, 0, 0, 1))))
        control = self.action2llm(action) + self.action_modality_embed
        # The first frame and the initial state are conditioning tokens.
        t = level * 1000 * .001
        v = video[340:] + self.time_embedder(t).to(video.dtype)
        a = control[1:] + self.time_embedder(t).to(control.dtype)
        gen = torch.cat((video[:340], v, control[:1], a))
        coords = positions(len(text), tokens.device)
        cos, sin = rotary(coords, self.inv_freq, gen.dtype)
        pos = tuple(tuple(F.pad(x, (0, 0, 0, 0, 0, 1)) for x in part)
                    for part in ((cos[:len(text)], sin[:len(text)]), (cos[len(text):], sin[len(text):])))
        text, gen = F.pad(text, (0, 0, 0, 1)), F.pad(gen, (0, 0, 0, 1))
        for layer in core.layers:
            text, gen = layer(text, gen, pos)
        hidden = core.norm_moe_gen(gen)[:-1]
        video = unpatchify(self.llm2vae(hidden[340:-33]), 34, 40)[:, :, :33]
        action = self.llm2action(hidden[-32:])
        video_loss = flow_loss(video.transpose(0, 1).flatten(1), video_target.transpose(0, 1).flatten(1))
        action_loss = flow_loss(action, action_target, 8)
        return video_loss * 10 + action_loss * 10, dict(loss_video=video_loss.detach(), loss_action=action_loss.detach())


def positions(length, device):
    """Use a shared 6 Hz clock for 15 Hz action frames and 4× compressed video."""
    text = torch.arange(length, device=device).expand(3, -1)
    t, h, w = torch.meshgrid(*(torch.arange(n, device=device) for n in (9, 17, 20)), indexing="ij")
    offset = length + 15000
    vision = torch.stack((t.float() * 1.6 + offset, h, w)).flatten(1)
    time = torch.arange(33, device=device, dtype=torch.float32) * .4 + offset
    zeros = torch.zeros_like(time)
    return torch.cat((text, vision, torch.stack((time, zeros, zeros))), dim=1)


def flow_loss(prediction, target, channels=None):
    """Exclude padding channels and count the conditioned frame in the temporal mean."""
    error = (F.pad(prediction, (0, 0, 1, 0)) - target).square()
    if channels is not None:
        error = torch.where(torch.arange(error.size(1), device=error.device) < channels, error, 0.)
    error = error * (torch.arange(len(error), device=error.device) > 0)[:, None]
    lengths = torch.full((1,), len(error), device=error.device, dtype=torch.long)
    sums = torch.segment_reduce(error.sum(1), "sum", lengths=lengths, unsafe=True)
    return (sums / (len(error) * (channels or error.size(1)))).mean()
