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


"""LeRobot π0.5 expert fine-tuning with the original OpenPI key conversion."""

import json
from pathlib import Path

import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.common.flow_matching import FlowConvention, make_flow_matching_inputs
from lerobot.policies.common.vla_utils import make_att_2d_masks, prepare_attention_masks_4d
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.processor.rename_processor import RenameObservationsProcessorStep
from safetensors.torch import load_file, save_file
from transformers.initialization import no_init_weights

from ...data.libero import action_windows as build_data


def load_policy(path: Path, tokenizer: str | None = None) -> PI05Policy:
    """Fail on missing weights, including when the native convenience loader would fall back."""
    options = ["--device=cpu", "--compile_model=false"]
    if tokenizer:
        options.extend(["--train_expert_only=true", "--dtype=float32", "--gradient_checkpointing=false",
                        f"--text_tokenizer_name={Path(tokenizer).resolve()}"])
    config = PreTrainedConfig.from_pretrained(path, local_files_only=True, cli_overrides=options)
    if config.type != "pi05":
        raise ValueError("Expected a LeRobot pi05 configuration")
    with no_init_weights():
        policy = PI05Policy(config)
    policy.model.paligemma_with_expert.paligemma.tie_weights(recompute_mapping=False)
    weights = load_file(path / "model.safetensors")
    if tokenizer:
        weights = policy._convert_openpi_state_dict(weights)
    policy.load_state_dict(weights, strict=True)
    return policy


class PI05(torch.nn.Module):
    """Joint PaliGemma and action-expert training for LIBERO (LeRobot b07adcc5)."""

    def __init__(self, policy: PI05Policy, reduction: str):
        super().__init__()
        self.policy = policy
        cfg = policy.config
        if cfg.rtc_training_max_delay or cfg.n_obs_steps != 1:
            raise ValueError("LIBERO training expects a single observation and no RTC prefix")
        self.action_dim = cfg.max_action_dim if reduction == "openpi" else cfg.output_features["action"].shape[0]

    def flow_loss(self, images: list, masks: list, tokens: torch.Tensor, token_mask: torch.Tensor,
                  actions: torch.Tensor, noise: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        """Run a fixed flow draw through both streams, supervising only the configured coordinates."""
        core = self.policy.model
        noisy, target, t = make_flow_matching_inputs(actions, noise, time, convention=FlowConvention.NOISE_AT_ONE)
        prefix, valid, blocks = core.embed_prefix(images, masks, tokens, token_mask)
        suffix, action_valid, action_blocks, cond = core.embed_suffix(noisy, t)
        valid = torch.cat((valid, action_valid), dim=1)
        blocks = torch.cat((blocks, action_blocks), dim=1)
        attention = prepare_attention_masks_4d(make_att_2d_masks(valid, blocks))
        (_, hidden), _ = core.paligemma_with_expert(
            attention_mask=attention, position_ids=valid.cumsum(1) - 1,
            inputs_embeds=[prefix, suffix], adarms_cond=[None, cond], use_cache=False,
        )
        velocity = core.action_out_proj(hidden[:, -actions.shape[1]:].float())
        error = torch.nn.functional.mse_loss(target, velocity, reduction="none")
        return error[..., :self.action_dim].mean()

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        """Sample a fresh flow per window and keep repeated final actions in the mean."""
        images, masks = self.policy._preprocess_images(inputs)
        actions = self.policy.prepare_action(inputs)
        core = self.policy.model
        noise = core.sample_noise(actions.shape, actions.device)
        time = core.sample_time(actions.shape[0], actions.device)
        loss = self.flow_loss(images, masks, inputs["observation.language.tokens"],
                              inputs["observation.language.attention_mask"], actions, noise, time)
        return loss, {}


class Recipe:
    """Use native quantile normalization and fixed-length action supervision."""

    count_name = "action_steps"

    def __init__(self, cfg: dict, device: torch.device):
        self.device = device
        root = Path(cfg["data"]["path"])
        policy = load_policy(Path(cfg["pretrained"]), cfg["model_args"]["tokenizer_path"])
        # Joint attention calls Gemma layers directly. Its unused LM head must never receive weight decay.
        policy.model.paligemma_with_expert.gemma_expert.lm_head.requires_grad_(False)
        config = policy.config
        self.dataset = build_data(root, config)
        stats = json.loads((root / "meta/pi05_stats.json").read_text())
        self.pre, self.post = make_pre_post_processors(policy_cfg=config, dataset_stats=stats)
        rename = RenameObservationsProcessorStep(rename_map={"observation.images.wrist_image": "observation.images.image2"})
        if not isinstance(self.pre.steps[0], RenameObservationsProcessorStep):
            raise ValueError("Expected the LeRobot observation rename step first")
        self.pre.steps[0] = rename
        self.model = PI05(policy, cfg["model_args"]["loss_reduction"]).to(device).train()

    def host_batch(self, samples: list) -> tuple[dict, int]:
        """π0.5 includes the repeated final actions in its native training mean."""
        inputs = self.pre(torch.utils.data.default_collate(samples))
        if "observation.images.image2" not in inputs:
            raise ValueError("Missing π0.5 wrist camera after preprocessing")
        return inputs, inputs["action"].shape[0] * inputs["action"].shape[1]

    def batch(self, samples: list) -> tuple[dict, int]:
        """Keep the original synchronous path for standalone recipe callers."""
        inputs, count = self.host_batch(samples)
        batch = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in inputs.items()}
        return batch, count

    def optimizer(self, model):
        """Train only the unfrozen expert and projections."""
        params = [p for p in model.parameters() if p.requires_grad]
        return torch.optim.AdamW(params, lr=2.5e-5, betas=(0.9, 0.95), weight_decay=0.01, foreach=False)

    def export(self, state: dict, path: Path, step: int) -> None:
        """Save all native keys, materializing tied weights for strict reloading."""
        self.model.policy.config.save_pretrained(path)
        weights = {}
        owners = set()
        for name, tensor in state.items():
            address = tensor.untyped_storage().data_ptr()
            weights[name.removeprefix("policy.")] = tensor.clone() if address in owners else tensor
            owners.add(address)
        save_file(weights, path / "model.safetensors")
        self.pre.save_pretrained(path)
        self.post.save_pretrained(path)
