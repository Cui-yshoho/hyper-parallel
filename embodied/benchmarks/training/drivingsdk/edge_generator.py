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

"""Run the patched Cosmos3 Edge MoT decoder with the Diffusers video inputs and weights."""

from functools import lru_cache
from types import SimpleNamespace

import torch
from torch import nn

from cosmos_framework.data.generator.sequence_packing.runtime import (
    from_und_gen_splits, get_gen_seq, get_und_seq, prepare_sequence_pack_metadata,
)
from cosmos_framework.model.generator.mot.attention import SplitInfo
from cosmos_framework.model.generator.mot.unified_mot import LayerTypes, MoTDecoderLayer


_PROJECTIONS = {
    "to_q": "q_proj", "to_k": "k_proj", "to_v": "v_proj", "to_out": "o_proj",
    "add_q_proj": "q_proj_moe_gen", "add_k_proj": "k_proj_moe_gen",
    "add_v_proj": "v_proj_moe_gen", "to_add_out": "o_proj_moe_gen",
    "norm_added_q": "q_norm_moe_gen", "norm_added_k": "k_norm_moe_gen",
}


@lru_cache(maxsize=1)
def _layout(device, text, video):
    """One causal prompt followed by a bidirectional video, shared across all layers."""
    lengths, modes, total = [text, video], ["causal", "full"], text + video
    # Diffusers already splits the two streams without padding. Do not add the
    # SDK batch packer's extra segment to the attention offsets.
    metadata = prepare_sequence_pack_metadata(
        sample_lens=[total], split_lens=lengths, attn_modes=modes,
        packed_und_token_indexes=torch.arange(text, device=device), device=device,
    )
    pack = dict(metadata.as_sequence_pack_fields(), max_num_tokens=total, is_sharded=False)
    return pack, SplitInfo(lengths, modes, [total], total)


class _Decoder(nn.Module):
    def __init__(self, config, index, original):
        super().__init__()
        with torch.device("meta"):
            self.layer = MoTDecoderLayer(
                config, layer_idx=index, layer_types=LayerTypes("nemotron_dense"),
                qk_norm_for_text=False, qk_norm_for_diffusion=True, use_und_k_norm_for_gen=True,
            )
        weights = {}
        for key, parameter in original.named_parameters():
            parts = key.split(".")
            if parts[0] == "self_attn":
                parts[1] = _PROJECTIONS.get(parts[1], parts[1])
            weights[".".join(parts)] = parameter
        # Keep the exact Parameter objects, optimizer order and freeze policy from the reference.
        for name, parameter in self.layer.named_parameters():
            parameter.requires_grad_(weights[name].requires_grad)
        self.layer.load_state_dict(weights, strict=True, assign=True)
        for name, parameter in self.layer.named_parameters():
            if parameter is not weights[name]:
                raise ValueError(f"Unexpected parameter replacement at {index}.{name}")

    def forward(self, und, gen, rotary):
        pack, mask = _layout(und.device, len(und), len(gen))
        positions = (from_und_gen_splits(rotary[0], rotary[2], pack),
                     from_und_gen_splits(rotary[1], rotary[3], pack))
        out, _, _ = self.layer(from_und_gen_splits(und, gen, pack), mask, positions)
        return get_und_seq(out), get_gen_seq(out)


def install_decoder(net):
    """Replace every MoT layer, leaving the video encoder and I/O projections unchanged."""
    cfg = net.config
    if (cfg.backbone_type != "cosmos3_edge_nemotron_dense" or cfg.hidden_act != "relu2"
            or cfg.qk_norm_for_text or not cfg.use_und_k_norm_for_gen or len(net.layers) != 28):
        raise ValueError("Expected the Cosmos3 Edge Nemotron decoder")
    config = SimpleNamespace(**dict(cfg), mlp_hidden_act=cfg.hidden_act, mlp_bias=False)
    trainable = {id(p) for p in net.parameters() if p.requires_grad}
    net.layers = nn.ModuleList(_Decoder(config, i, layer) for i, layer in enumerate(net.layers))
    if {id(p) for p in net.parameters() if p.requires_grad} != trainable:
        raise ValueError("DrivingSDK changed the trainable parameter set")
