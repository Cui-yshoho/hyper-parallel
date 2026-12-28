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

"""Local-only upstream model loading for the separate OpenPI and Isaac-GR00T environments."""

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch


def openpi_model(weights):
    """Load the unconverted OpenPI weights with the upstream Transformers overlay."""
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
    from safetensors.torch import load_model
    from transformers.modeling_utils import no_init_weights

    config = SimpleNamespace(pi05=True, action_dim=32, action_horizon=50, paligemma_variant="gemma_2b",
                             action_expert_variant="gemma_300m", dtype="float32", pytorch_compile_mode=None)
    with no_init_weights():
        model = PI0Pytorch(config)
    model.paligemma_with_expert.paligemma.tie_weights()
    load_model(model, str(weights / "pi05_libero_base/model.safetensors"), strict=True)
    model.paligemma_with_expert.paligemma.requires_grad_(False)
    model.paligemma_with_expert.gemma_expert.lm_head.requires_grad_(False)
    model.train()
    model.paligemma_with_expert.paligemma.eval()
    return model


def isaac_model(weights):
    """Build the backbone from local config, then load every tensor from the NVIDIA checkpoint."""
    from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7, Gr00tN1d7Config
    from gr00t.model.modules.qwen3_backbone import Qwen3Backbone
    from safetensors.torch import load_file
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration, Qwen3VLProcessor
    from transformers.modeling_utils import no_init_weights

    source = weights / "GR00T-N1.7-3B"
    cfg = Gr00tN1d7Config(**json.loads((source / "config.json").read_text()))
    cfg.tune_llm = cfg.tune_visual = cfg.use_flash_attention = False
    local = weights / "Cosmos-Reason2-2B-processor"
    processor = Qwen3VLProcessor.from_pretrained(str(local), local_files_only=True)

    def backbone(*_args, **_kwargs):
        config = Qwen3VLConfig.from_pretrained(str(local), local_files_only=True)
        config.text_config.num_hidden_layers = cfg.select_layer
        return Qwen3VLForConditionalGeneration(config)

    # NPU Conv3d does not implement NVIDIA's optional channels_last_3d layout.
    with (no_init_weights(),
          patch.object(Qwen3Backbone, "_apply_vision_patch_embed_channels_last", lambda self: None),
          patch.object(Qwen3VLForConditionalGeneration, "from_pretrained", backbone),
          patch.object(Qwen3VLProcessor, "from_pretrained", return_value=processor)):
        model = Gr00tN1d7(cfg, transformers_loading_kwargs={"local_files_only": True})
    state = {}
    for file in sorted(source.glob("model*.safetensors")):
        state.update(load_file(file))
    model.load_state_dict(state, strict=True)
    model.float()
    model.backbone.model.lm_head.weight = model.backbone.model.get_input_embeddings().weight
    model.backbone._reset_rotary_inv_freq()
    return model.train()


def load_upstream(pi):
    """Normalize TF4/TF5 names only for comparison. Retain the upstream module objects."""
    weights = Path(os.environ["ASSET_ROOT"]) / "hf_weights"
    model = openpi_model(weights) if pi else isaac_model(weights)
    named = dict(model.named_parameters())
    if pi:
        named = {n.replace("vision_tower.vision_model.", "vision_tower.").replace(
            "paligemma.model.language_model.embed_tokens.weight", "paligemma.lm_head.weight"): p
                 for n, p in named.items()}
        if len(named) != len(list(model.parameters())):
            raise ValueError("Ambiguous tied OpenPI parameter names")
    return model, named


def optimizer_groups(model, named, pi):
    """Build the agreed expert-only or action-head-only AdamW recipe independently."""
    names = [name for name, p in named.items() if p.requires_grad]
    if pi:
        return [dict(names=names, lr=2.5e-5, betas=[0.9, 0.95], eps=1e-8, weight_decay=0.01)]
    from transformers.trainer_pt_utils import get_parameter_names

    patterns = [r"bias", r"layernorm", r"rmsnorm", r"(?:^|\.)norm(?:$|\.)", r"_norm(?:$|\.)"]
    decay = set(get_parameter_names(model, [torch.nn.LayerNorm], patterns))
    return [dict(names=[n for n in names if (n in decay) == active], lr=1e-4, betas=[0.9, 0.999],
                 eps=1e-8, weight_decay=1e-5 if active else 0.0) for active in (True, False)]
