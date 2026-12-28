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
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.processor.rename_processor import RenameObservationsProcessorStep
from safetensors.torch import load_file, save_file
from transformers.initialization import no_init_weights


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


def build_data(root: Path, config):
    """Read the action horizon specified by the policy."""
    fps = json.loads((root / "meta/info.json").read_text())["fps"]
    times = {"action": [i / fps for i in config.action_delta_indices]}
    return LeRobotDataset("nvidia/LIBERO_LeRobot_v3", root=root, delta_timestamps=times,
                          video_backend="pyav", return_uint8=False)


class Objective(torch.nn.Module):
    """Keep the native scalar loss and omit vector diagnostics from scalar logging."""

    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, inputs):
        loss, _ = self.policy(inputs)
        return loss, {}


class OpenPIObjective(Objective):
    """Use OpenPI's mean over the entire padded flow target, including inactive motors."""

    def forward(self, inputs):
        policy = self.policy
        images, masks = policy._preprocess_images(inputs)
        actions = policy.prepare_action(inputs)
        core = policy.model
        noise = core.sample_noise(actions.shape, actions.device)
        time = core.sample_time(actions.shape[0], actions.device)
        losses = core(images, masks, inputs["observation.language.tokens"],
                      inputs["observation.language.attention_mask"], actions, noise, time)
        return losses.mean(), {}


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
        objective = OpenPIObjective if cfg["model_args"].get("loss_reduction") == "openpi" else Objective
        self.model = objective(policy).to(device).train()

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
