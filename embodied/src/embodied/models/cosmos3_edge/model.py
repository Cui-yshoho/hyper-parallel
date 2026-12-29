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

"""NVIDIA Cosmos3-Edge and OpenWAM single-system action tokens on LIBERO."""

from pathlib import Path

import openwam
from omegaconf import OmegaConf
from openwam.model import build_architecture, resolve_architecture_config
from openwam.model.video_backbone.cosmos3.component_specs import (
    copy_cosmos3_artifacts,
    generate_cosmos3_component_specs,
)

from ..openwam_alpha.model import JointObjective, Recipe as OpenWAMRecipe


def model_settings(source: Path):
    """Resolve upstream single-system defaults without changing Hydra global state."""
    configs = Path(openwam.__file__).resolve().parents[1] / "configs/model"
    model = OmegaConf.load(configs / "single_system.yaml")
    del model.defaults
    model.action_backbone = OmegaConf.load(configs / "action_backbone/shared_action_backbone.yaml")
    model.video_backbone = OmegaConf.load(configs / "video_backbone/cosmos3_edge.yaml")
    model.video_backbone.model_path = str(source.resolve())
    return OmegaConf.create({"model": model, "training": {"mixed_precision": "bf16"}})


class CosmosObjective(JointObjective):
    """Preserve the upstream FP32 time projection inside the BF16 generation path."""

    def fsdp_units(self) -> tuple:
        """Shard the time MLP as a separate uniform-dtype parameter group."""
        return (self.architecture.video_backbone.dit.time_embedder,)


class Recipe(OpenWAMRecipe):
    """Train the generation stream and joint action head with frozen understanding and VAE."""

    objective_type = CosmosObjective

    @staticmethod
    def _load(source):
        settings = model_settings(source)
        spec = resolve_architecture_config(settings.model)
        return build_architecture(spec.registry_name, spec.params), settings

    @staticmethod
    def _offloaded_encoders(backbone):
        # The text stream is integrated into the transformer. The smaller VAE stays resident.
        if any(p.requires_grad for p in backbone.vae.parameters()):
            raise ValueError("Cosmos3-Edge requires a frozen VAE")
        return {}

    def _export_config(self, path):
        settings = model_settings(self.source)
        if hasattr(self.model.architecture.action_backbone.input_proj, "action_positions"):
            settings.edge_action_positions = True
        specs = generate_cosmos3_component_specs(self.source, has_vae=True)
        if not specs:
            raise ValueError("Missing Cosmos3-Edge tokenizer")
        settings.model.video_backbone.update(specs)
        settings.model.video_backbone.model_path = None
        copy_cosmos3_artifacts(str(path), str(self.source))
        OmegaConf.save(settings, path / "config.yaml")
