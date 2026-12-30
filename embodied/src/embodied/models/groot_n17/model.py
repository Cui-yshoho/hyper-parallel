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
from lerobot.configs import FeatureType
from lerobot.policies.common.flow_matching import FlowConvention, make_flow_matching_inputs, sample_noise
from lerobot.policies.factory import make_policy_config, make_pre_post_processors
from lerobot.policies.groot.modeling_groot import GrootPolicy
from lerobot.utils.constants import IMAGENET_STATS
from lerobot.utils.feature_utils import dataset_to_policy_features

from ...data.libero import action_windows


class GR00T(GrootPolicy):
    """N1.7 flow training using the LeRobot b07adcc5 backbone, DiT and checkpoint layout."""

    def __init__(self, config, *, isaac: bool):
        super().__init__(config)
        self.isaac = isaac

    def sample_noise(self, actions: torch.Tensor) -> torch.Tensor:
        """Follow each reference's normal kernel without changing unrelated draws."""
        if self.isaac:
            return torch.randn(actions.shape, device=actions.device, dtype=actions.dtype)
        return sample_noise(actions.shape, actions.device, dtype=actions.dtype)

    def flow_loss(self, inputs: dict) -> torch.Tensor:
        """Condition the action DiT on vision, language, embodiment and state history."""
        core = self._groot_model
        head = core.action_head
        vision, batch = core.prepare_input(inputs)
        features = core.backbone(vision)
        head.set_frozen_modules_to_eval_mode()
        features = head.process_backbone_output(features)
        embodiment = batch.embodiment_id
        if batch.state.shape[1] != head.config.state_history_length:
            raise ValueError("Incorrect GR00T state history length")
        state = head.state_encoder(batch.state.view(len(batch.state), 1, -1), embodiment)
        if head.training and head.state_dropout_prob > 0:
            dropped = torch.rand(len(state), device=state.device) < head.state_dropout_prob
            state = state * (1 - dropped[:, None, None].to(state.dtype))

        actions = batch.action
        noise = self.sample_noise(actions)
        t = head.sample_time(len(actions), device=actions.device, dtype=actions.dtype)
        noisy, target, time = make_flow_matching_inputs(actions, noise, t, convention=FlowConvention.NOISE_AT_ZERO)
        buckets = (time * head.num_timestep_buckets).long()
        tokens = head.action_encoder(noisy, buckets, embodiment)
        if head.config.add_pos_embed:
            tokens = tokens + head.position_embedding(torch.arange(tokens.size(1), device=tokens.device))[None]
        masks = {}
        if head.config.use_alternate_vl_dit:
            masks = dict(image_mask=features.image_mask, backbone_attention_mask=features.backbone_attention_mask)
        hidden, _ = head.model(
            hidden_states=torch.cat((state, tokens), dim=1), encoder_hidden_states=features.backbone_features,
            encoder_attention_mask=features.backbone_attention_mask, timestep=buckets,
            return_all_hidden_states=True, **masks,
        )
        prediction = head.action_decoder(hidden, embodiment)[:, -actions.size(1):]
        error = torch.nn.functional.mse_loss(prediction, target, reduction="none")
        return (error * batch.action_mask).sum() / (batch.action_mask.sum() + 1e-6)

    def forward(self, batch: dict) -> tuple[torch.Tensor, dict]:
        """Apply N1.7 autocast at the same boundary as the reference policy."""
        inputs = self._filter_groot_inputs(batch, include_action=True)
        with torch.autocast(self._groot_model.device.type, dtype=torch.bfloat16, enabled=self.config.use_bf16):
            return self.flow_loss(inputs), {}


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
        features = dataset_to_policy_features(meta.features)
        config.output_features = {k: v for k, v in features.items() if v.type is FeatureType.ACTION}
        config.input_features = {k: v for k, v in features.items() if k not in config.output_features}
        self.model = GR00T(config, isaac=cfg["model_args"]["numerics"] == "isaac")
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=config, pretrained_path=str(checkpoint), dataset_meta=meta, dataset_stats=meta.stats,
            preprocessor_overrides={"groot_n1_7_vlm_encode_v1": {"model_name": cfg["model_args"]["processor_path"]}},
        )
        if self.model.isaac:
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
        if self.model.isaac:
            (path / "isaac_numerics").write_text("1\n", encoding="utf-8")
        for name, owner in self.aliases.items():
            state[name] = state[owner]
        save_torch_state_dict(state, str(path), max_shard_size="64GB")
        self.pre.save_pretrained(path)
        self.post.save_pretrained(path)
