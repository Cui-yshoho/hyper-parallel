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

"""Cosmos3-Edge VideoPhy-2 training with HF SigLIP2 and alternating Nemotron blocks."""

import json
from pathlib import Path
from types import SimpleNamespace

import torch
from einops import rearrange
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers.activations import ACT2FN
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.modeling_outputs import CausalLMOutput
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLModel, Qwen3VLTextRMSNorm, Qwen3VLTextRotaryEmbedding, apply_rotary_pos_emb,
)
from transformers.models.siglip2.modeling_siglip2 import Siglip2VisionConfig, Siglip2VisionTransformer

from .model import Reasoner


def native_name(key):
    """Expand the paired Diffusers block layout into alternating attention and MLP layers."""
    if key in ("embed_tokens.weight", "norm.weight"):
        return "model.language_model." + ("embeddings.weight" if key == "embed_tokens.weight" else "norm_f.weight")
    if not key.startswith("layers."):
        return key
    _, index, part = key.split(".", 2)
    if part == "self_attn.k_norm_und_for_gen.weight":
        return None  # Used only by the diffusion stream.
    offset = int(part.startswith(("mlp.", "post_attention_layernorm.")))
    if part.startswith("self_attn."):
        projection = {"to_q": "q", "to_k": "k", "to_v": "v", "to_out": "o"}[part.split(".")[1]]
        name = f"mixer.{projection}_proj.weight"
    elif part.startswith("mlp."):
        name = "mixer." + part.removeprefix("mlp.")
    elif part in ("input_layernorm.weight", "post_attention_layernorm.weight"):
        name = "norm.weight"
    else:
        raise ValueError(f"Unknown Edge weight {key}")
    return f"model.language_model.layers.{2 * int(index) + offset}.{name}"


def load_edge(root: Path):
    """Read only tensors listed by the Reasoner index, or a native SFT export."""
    config = json.loads((root / "config.json").read_text())
    if config["model_type"] != "cosmos3_edge":
        raise ValueError("Expected Cosmos3-Edge Reasoner")
    with torch.device("meta"):
        model = EdgeReasoner(config)
    index = root / "model.safetensors.index.json"
    if index.is_file():
        files = json.loads(index.read_text())["weight_map"]
    else:
        with safe_open(root / "model.safetensors", framework="pt") as weights:
            files = dict.fromkeys(weights.keys(), "model.safetensors")
    state = {}
    for filename in sorted(set(files.values())):
        with safe_open(root / filename, framework="pt") as weights:
            for key, shard in files.items():
                if shard != filename:
                    continue
                name = native_name(key)
                if name is not None:
                    if name in state:
                        raise ValueError(f"Duplicate Edge tensor {name}")
                    state[name] = weights.get_tensor(key).float()
    model.load_state_dict(state, strict=True, assign=True)
    return model


class Projector(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        dim = cfg.input_hidden_size
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.linear_fc1 = nn.Linear(dim * cfg.spatial_merge_size ** 2, cfg.merger_intermediate_size)
        self.linear_fc2 = nn.Linear(cfg.merger_intermediate_size, cfg.out_hidden_size)

    def forward(self, x, h, w):
        x = rearrange(x, "t (h i w j) d -> (t h w) (i j) d", h=h // 2, w=w // 2, i=2, j=2)
        x = self.norm(x).flatten(1)
        return self.linear_fc2(F.gelu(self.linear_fc1(x)))


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.head_dim = cfg.head_dim
        self.num_key_value_groups = cfg.num_attention_heads // cfg.num_key_value_heads
        self.is_causal = True
        kv = cfg.num_key_value_heads * self.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, kv, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, kv, bias=False)
        self.o_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)

    def forward(self, x, mask, rope):
        q, k, v = [p(x).unflatten(-1, (-1, self.head_dim)).transpose(1, 2)
                   for p in (self.q_proj, self.k_proj, self.v_proj)]
        q, k = apply_rotary_pos_emb(q, k, *rope)
        out, _ = sdpa_attention_forward(self, q, k, v, mask, scaling=self.head_dim ** -0.5)
        return self.o_proj(out.flatten(2))


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)
        self.act = ACT2FN[cfg.hidden_act]

    def forward(self, x, mask, rope):
        return self.down_proj(self.act(self.up_proj(x)))


class Residual(nn.Module):
    def __init__(self, cfg, mixer):
        super().__init__()
        self.norm = Qwen3VLTextRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mixer = mixer(cfg)

    def forward(self, x, mask, rope):
        return x + self.mixer(self.norm(x.float()), mask, rope)


class Decoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.embeddings = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(Residual(cfg, cls) for _ in range(cfg.num_hidden_layers) for cls in (Attention, MLP))
        cfg.rope_scaling = cfg.rope_parameters
        cfg.rope_theta = cfg.rope_parameters["rope_theta"]
        with torch.device("cpu"):
            self.rotary_emb = Qwen3VLTextRotaryEmbedding(cfg, device="cpu")
        self.norm_f = Qwen3VLTextRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def forward(self, x, positions, valid):
        rope = self.rotary_emb(x, positions)
        mask = torch.ones(x.size(1), x.size(1), device=x.device, dtype=torch.bool).tril()
        mask = mask & valid[:, None, None, :].bool()
        for layer in self.layers:
            if self.training and torch.is_grad_enabled():
                x = checkpoint(layer, x, mask, rope, use_reentrant=False)
            else:
                x = layer(x, mask, rope)
        return self.norm_f(x)


class EdgeReasoner(nn.Module):
    """Single-video SFT with FP32 master weights, frozen vision and trainable projector."""

    def __init__(self, config):
        super().__init__()
        self.raw_config = config
        vision = Siglip2VisionConfig(**config["vision_config"], vision_use_head=False)
        vision._attn_implementation = "sdpa"
        self.config = SimpleNamespace(**{**config, "vision_config": vision})
        text = SimpleNamespace(**config["text_config"])
        self.model = nn.Module()
        self.model.visual = Siglip2VisionTransformer(vision)
        self.model.projector = Projector(SimpleNamespace(**config["projector_config"]))
        self.model.language_model = Decoder(text)
        self.lm_head = nn.Linear(text.hidden_size, text.vocab_size, bias=False)

    @property
    def visual(self):
        return self.model.visual

    @property
    def language_model(self):
        return self.model.language_model

    def forward(self, input_ids, attention_mask, video_grid_thw, pixel_values_videos, labels=None, **kwargs):
        (t, h, w), = video_grid_thw.tolist()
        pixels = pixel_values_videos.reshape(t, h * w, -1)
        shapes = torch.tensor([[h, w]]).expand(t, 2)
        features = self.visual(pixels, attention_mask=None, spatial_shapes=shapes).last_hidden_state
        visual = self.model.projector(features, h, w)
        x = self.language_model.embeddings(input_ids)
        mask = (input_ids == self.config.video_token_id).unsqueeze(-1)
        x = x.masked_scatter(mask, visual.to(x))
        positions, _ = Qwen3VLModel.get_rope_index(self, input_ids, video_grid_thw=video_grid_thw,
                                                  attention_mask=attention_mask)
        hidden = self.language_model(x, positions, attention_mask)
        logits = self.lm_head(hidden).float()
        loss = None if labels is None else Reasoner.answer_loss(logits, labels)
        return CausalLMOutput(logits=logits, loss=loss)

    def save_pretrained(self, path, state_dict):
        from huggingface_hub import save_torch_state_dict

        save_torch_state_dict(state_dict, path, metadata={"format": "pt"})
        (path / "config.json").write_text(json.dumps(self.raw_config, indent=2))
