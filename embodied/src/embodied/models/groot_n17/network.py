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

"""Frozen Cosmos-Reason2 features and embodiment-conditioned GR00T N1.7 action head."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

from .dit import ActionDiT, VisionLanguageMixer


class Backbone(nn.Module):
    """Expose the selected decoder layer before the final language normalization."""

    def __init__(self, processor_path, depth):
        super().__init__()
        config = Qwen3VLConfig.from_pretrained(processor_path, local_files_only=True)
        if not 0 < depth <= config.text_config.num_hidden_layers:
            raise ValueError("Invalid Cosmos-Reason2 decoder depth")
        config.text_config.num_hidden_layers = depth
        self.model = Qwen3VLForConditionalGeneration(config).float()
        self.model.lm_head.weight = self.model.model.language_model.embed_tokens.weight
        self.requires_grad_(False)

    def forward(self, batch):
        core = self.model.model
        valid = batch["attention_mask"]
        ids = batch["input_ids"]
        image = ids == self.model.config.image_token_id
        types = batch.get("mm_token_type_ids")
        if types is None:
            types = image.int()
        positions = core.compute_3d_position_ids(
            input_ids=ids, image_grid_thw=batch["image_grid_thw"], attention_mask=valid,
            mm_token_type_ids=types, inputs_embeds=None, past_key_values=None, video_grid_thw=None,
        )
        # The N1.7 checkpoint uses the temporal axis as the extra causal position row.
        if positions.size(0) == 3:
            positions = torch.cat((positions[:1], positions), dim=0)
        features = []
        hook = core.language_model.layers[-1].register_forward_hook(
            lambda _layer, _args, output: features.append(output)
        )
        try:
            core(input_ids=ids, attention_mask=valid, pixel_values=batch["pixel_values"],
                 image_grid_thw=batch["image_grid_thw"], mm_token_type_ids=types,
                 position_ids=positions, use_cache=False)
        finally:
            hook.remove()
        return features[0], image, valid == 1


class GroupLinear(nn.Module):
    """Select one matrix and bias per embodiment in a batch."""

    def __init__(self, count, inputs, outputs):
        super().__init__()
        self.W = nn.Parameter(torch.empty(count, inputs, outputs))
        self.b = nn.Parameter(torch.empty(count, outputs))

    def forward(self, x, ids):
        return torch.bmm(x, self.W[ids]) + self.b[ids][:, None]


class GroupMLP(nn.Module):
    """Project either the state vector or the decoded action tokens."""

    def __init__(self, count, inputs, hidden, outputs):
        super().__init__()
        self.layer1 = GroupLinear(count, inputs, hidden)
        self.layer2 = GroupLinear(count, hidden, outputs)

    def forward(self, x, ids):
        return self.layer2(F.relu(self.layer1(x, ids)), ids)


class ActionEncoder(nn.Module):
    """Fuse noisy actions with a sinusoidal embedding of the discrete time."""

    def __init__(self, count, actions, width):
        super().__init__()
        self.W1 = GroupLinear(count, actions, width)
        self.W2 = GroupLinear(count, width * 2, width)
        self.W3 = GroupLinear(count, width, width)

    def forward(self, actions, buckets, ids):
        tokens = self.W1(actions, ids)
        half = tokens.shape[-1] // 2
        exponent = -torch.arange(half, dtype=torch.float32, device=tokens.device) * (math.log(10000.) / half)
        angles = buckets[:, None, None].float() * exponent.exp()
        time = torch.cat((angles.sin(), angles.cos()), -1).expand_as(tokens).to(tokens.dtype)
        x = self.W2(torch.cat((tokens, time), dim=-1), ids)
        return self.W3(x * x.sigmoid(), ids)


class ActionHead(nn.Module):
    """Share the action velocity field between flow matching and Euler inference."""

    def __init__(self, config):
        super().__init__()
        dit = config["diffusion_model_cfg"]
        width = dit["num_attention_heads"] * dit["attention_head_dim"]
        context = config["backbone_embedding_dim"]
        count, hidden = config["max_num_embodiments"], config["hidden_size"]
        actions = config["max_action_dim"]
        self.model = ActionDiT(dit, context)
        self.state_encoder = GroupMLP(count, config["max_state_dim"], hidden, width)
        self.action_encoder = ActionEncoder(count, actions, width)
        self.action_decoder = GroupMLP(count, dit["output_dim"], hidden, actions)
        self.vlln = nn.LayerNorm(context)
        self.vl_self_attention = VisionLanguageMixer(config["vl_self_attention_cfg"])
        self.position_embedding = nn.Embedding(config["max_seq_len"], width)
        self.beta = torch.distributions.Beta(config["noise_beta_alpha"], config["noise_beta_beta"])
        self.scale = config["noise_s"]
        self.dropout = config["state_dropout_prob"]

    def sample_time(self, batch_size, device, dtype):
        sample = self.beta.sample((batch_size,)).to(device=device, dtype=dtype)
        return (1 - sample) * self.scale

    def condition(self, features, state, ids):
        context = self.vl_self_attention(self.vlln(features))
        if state.shape[1] != 1:
            raise ValueError("Expected one GR00T state frame")
        state = self.state_encoder(state, ids)
        if self.training and self.dropout > 0:
            dropped = torch.rand(len(state), device=state.device) < self.dropout
            state = state * (1 - dropped[:, None, None].to(state.dtype))
        return context, state

    def forward(self, actions, buckets, ids, context, state, image, valid):
        tokens = self.action_encoder(actions, buckets, ids)
        tokens = tokens + self.position_embedding(torch.arange(tokens.size(1), device=tokens.device))[None]
        hidden = self.model(torch.cat((state, tokens), dim=1), buckets, context, image, valid)
        return self.action_decoder(hidden, ids)[:, -actions.size(1):]
