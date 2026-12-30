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

"""Independent Cosmos3-Edge video and action training on OpenWAM-LIBERO."""

import shutil

import torch
from omegaconf import OmegaConf
from safetensors.torch import load_file

from ..openwam_alpha.checkpoint import latest
from ..openwam_alpha.model import JointObjective, Recipe as OpenWAMRecipe
from .backbone import Edge
from .position import enable_action_positions


class CosmosObjective(JointObjective):
    """Keep the FP32 time projection in a separate FSDP group."""

    def fsdp_units(self) -> tuple:
        return (self.architecture.video_backbone.dit.time_embedder,)


def load_architecture(path):
    """Restore a full export using only the local configuration and weights."""
    cfg = OmegaConf.load(path / "config.yaml")
    net = Edge(path, reload=True)
    if cfg.get("edge_action_positions", False):
        enable_action_positions(net)
    net.load_state_dict(load_file(latest(path)), strict=True, assign=True)
    return net, cfg


class Recipe(OpenWAMRecipe):
    """Train the generation stream and joint action head with frozen understanding and VAE."""

    objective_type = CosmosObjective

    @staticmethod
    def _setup(net, settings, device):
        net.action_backbone.bfloat16()
        net.video_backbone.dit.time_embedder.float()
        net.to(device=device).train()
        net.video_backbone.vae.eval()

    @staticmethod
    def _load(source):
        return Edge(source), None

    @staticmethod
    def _offloaded_encoders(backbone):
        return {}

    def _export_config(self, path):
        video = self.model.architecture.video_backbone
        video.dit.save_config(path / "transformer")
        video.vae.save_config(path / "vae")
        shutil.copytree(self.source / "text_tokenizer", path / "text_tokenizer")
        settings = OmegaConf.create({
            "model": {
                "architecture": dict(framework="single_system", variant="vanilla", action_dim=80,
                                     state_dim=80, use_proprioception=True, attention_mask_mode="mutual",
                                     video_attention_mask_mode="first_frame_causal", bridge_layers=None,
                                     bridge_interval=1),
                "action_backbone": dict(action_decoder_hidden_dim=1024, expert_ffn_dim=4096),
                "video_backbone": dict(name="cosmos3_edge", model_path=None, shift_video=5., use_system_prompt=False,
                                       prompt_templates=True, max_text_tokens=512, fps=24.,
                                       prompt_duration_template=True, text_encoder_dropout=0., freeze_und=True,
                                       components=[dict(attr="vae", source="state_dict", sub_module="vae")]),
                "freeze": ["video_backbone.vae"],
            },
            "training": {"mixed_precision": "bf16"},
        })
        if hasattr(self.model.architecture.action_backbone.input_proj, "action_positions"):
            settings.edge_action_positions = True
        OmegaConf.save(settings, path / "config.yaml")
