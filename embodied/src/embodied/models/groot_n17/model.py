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

"""GR00T N1.7 adapter for raw NVIDIA checkpoints and LeRobot LIBERO data."""

from pathlib import Path

import torch
from huggingface_hub import save_torch_state_dict
from lerobot.policies.factory import make_policy, make_policy_config, make_pre_post_processors
from lerobot.utils.constants import IMAGENET_STATS

from ...data.libero import action_windows


class Recipe:
    """Retain native action supervision, optimizer groups and policy processors."""

    count_name = "valid_action_elements"

    def __init__(self, cfg: dict, device: torch.device):
        self.device = device
        checkpoint = Path(cfg["pretrained"]).resolve()
        chunk_size = cfg["model_args"].get("chunk_size", 40)
        config = make_policy_config(
            "groot", pretrained_path=checkpoint, device="cpu", base_model_path=str(checkpoint),
            chunk_size=chunk_size, n_action_steps=chunk_size,
            embodiment_tag=cfg["model_args"].get("embodiment_tag", "libero_sim"),
            use_flash_attention=False, optimizer_fused=False,
        )
        self.dataset = action_windows(Path(cfg["data"]["path"]), config, return_uint8=True)
        meta = self.dataset.meta
        for key in meta.camera_keys:
            if key not in meta.depth_keys:
                meta.stats.setdefault(key, {}).update(
                    {k: torch.tensor(v, dtype=torch.float32) for k, v in IMAGENET_STATS.items()})
        for feature in meta.features.values():
            if feature.get("names") == ["height", "width", "rgb"]:
                feature["names"][-1] = "channels"
        self.model = make_policy(config, ds_meta=meta, defer_weight_load=True)
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=config, pretrained_path=str(checkpoint), dataset_meta=meta, dataset_stats=meta.stats,
            preprocessor_overrides={"groot_n1_7_vlm_encode_v1": {"model_name": cfg["model_args"]["processor_path"]}},
        )
        self.isaac = cfg["model_args"].get("numerics") == "isaac"
        if self.isaac:
            from .isaac import use_isaac_numerics

            use_isaac_numerics(self.model)
        self.model.to(device).train()
        # Gathering each name separately would turn tied embeddings into unexpected duplicate weights.
        self.aliases = {}
        owners = {}
        for name, param in self.model.named_parameters(remove_duplicate=False):
            owner = owners.setdefault(id(param), name)
            if name != owner:
                self.aliases[name] = owner

    def batch(self, samples: list) -> tuple[dict, int]:
        """Count only supervised coordinates, including padding in neither rank nor step weight."""
        inputs = self.pre(torch.utils.data.default_collate(samples))
        return inputs, int(inputs["action_mask"].sum())

    def optimizer(self, model: torch.nn.Module) -> torch.optim.Optimizer:
        """Use LeRobot's native decay groups."""
        cfg = model.config
        return torch.optim.AdamW(model.get_optim_params(), lr=cfg.optimizer_lr, betas=cfg.optimizer_betas,
                                 eps=cfg.optimizer_eps, weight_decay=cfg.optimizer_weight_decay,
                                 fused=cfg.optimizer_fused)

    def export(self, state: dict, path: Path, step: int) -> None:
        """Export the native LeRobot policy and preprocessing pipelines."""
        self.model.config.save_pretrained(path)
        if self.isaac:
            (path / "isaac_numerics").write_text("1\n", encoding="utf-8")
        for name, owner in self.aliases.items():
            state[name] = state[owner]
        save_torch_state_dict(state, str(path), max_shard_size="64GB")
        self.pre.save_pretrained(path)
        self.post.save_pretrained(path)
