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


"""Complete FastWAM MoT, supervised by native action and video flow matching."""

import shutil
from pathlib import Path

import fastwam
import torch
from fastwam.runtime import create_fastwam
from omegaconf import OmegaConf

from ..conditioning import online_encoders, place_encoders
from .processor import build_dataset, load_processor, prepare


def settings():
    """Resolve the paired configs from an editable FastWAM checkout."""
    root = Path(fastwam.__file__).resolve().parents[2] / "configs"
    return OmegaConf.create({"model": OmegaConf.load(root / "model/fastwam.yaml"),
                             "data": OmegaConf.load(root / "data/libero_2cam_lerobot_v30.yaml")})


def rotary(tables, f: int, h: int, w: int):
    """Concatenate real/imaginary pairs on Ascend, which lacks complex cat."""
    axes = []
    for axis, (table, size) in enumerate(zip(tables, (f, h, w))):
        shape = [1, 1, 1, -1, 2]
        shape[axis] = size
        axes.append(torch.view_as_real(table[:size]).reshape(shape).expand(f, h, w, -1, 2))
    return torch.view_as_complex(torch.cat(axes, dim=-2).reshape(f * h * w, 1, -1, 2))


def load_policy(config, checkpoint: Path, wan: Path, device: torch.device):
    """Build the native model and require complete trained experts and state projection."""
    config.model.update({"load_text_encoder": True, "skip_dit_load_from_pretrain": True,
                         "action_dit_pretrained_path": None, "redirect_common_files": False,
                         "mot_checkpoint_mixed_attn": False, "compile_training_denoise": False})
    args = OmegaConf.to_container(config.model, resolve=True)
    args.pop("_target_")
    args.update(model_id=str(wan.resolve()), tokenizer_model_id=str(wan.resolve()),
                device=str(device), model_dtype=torch.bfloat16)
    net = create_fastwam(**args)
    payload = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
    for key in ("mot", "proprio_encoder"):
        getattr(net, key).load_state_dict(payload[key], strict=True)
    net.requires_grad_(False).eval()
    for module in (net.mot, net.proprio_encoder):
        module.requires_grad_(True).train()
    net._vae_encode_compiled = net.vae.model.encode
    if device.type == "npu":
        expert = net.video_expert
        expert.get_freqs = lambda f, h, w: rotary(expert.freqs, f, h, w)
    return net


def load_export(path: Path, wan: Path, device: torch.device):
    """Reload both the policy and its observation and action transforms."""
    config = OmegaConf.load(path / "config.yaml")
    processor = load_processor(config.data.train, path / "dataset_stats.json", training=False)
    policy = load_policy(config, path / "policy.pt", wan, device)
    return policy.eval(), processor, config.data.train


class Objective(torch.nn.Module):
    """Register shared experts once and use the native joint forward on those same modules."""

    def __init__(self, policy):
        super().__init__()
        self.mot = policy.mot
        self.proprio_encoder = policy.proprio_encoder
        self.native_loss = policy.training_loss

    def forward(self, sample):
        return self.native_loss(sample)


class Recipe:
    """Keep frozen encoders external to sharded training and checkpoint state."""

    count_name = "samples"

    def __init__(self, cfg: dict, device: torch.device):
        self.optimizer_options = dict(lr=1e-4, weight_decay=0.01, foreach=False, eps=1e-8,
                                      betas=(0.9, cfg["model_args"]["adam_beta2"]))
        self.config = settings()
        self.root = Path(cfg["pretrained"])
        self.stats = self.root / "libero_uncond_2cam224_dataset_stats.json"
        self.dataset = build_dataset(Path(cfg["data"]["path"]), self.config.data.train)
        self.processor = load_processor(self.config.data.train, self.stats)
        self.device = device
        self.wan = Path(cfg["model_args"]["wan_path"])
        self.policy = load_policy(self.config, self.root / "libero_uncond_2cam224.pt", self.wan, device)
        self.encoders = place_encoders({"text_encoder": self.policy.text_encoder},
                                       cfg.get("resident_encoders", []), device)
        self.model = Objective(self.policy)

    @torch.no_grad()
    def batch(self, samples: list) -> tuple[dict, int]:
        """Encode prompts before gathering MoT shards, keeping the VAE online."""
        batch = torch.utils.data.default_collate([prepare(sample, self.processor) for sample in samples])
        with online_encoders(self.encoders, self.device) as timings:
            batch["context"], batch["context_mask"] = self.policy.encode_prompt(batch.pop("prompt"))
        self.encoder_timings = timings
        return batch, len(samples)

    def optimizer(self, model):
        """Use the FastWAM recipe's constant learning rate."""
        return torch.optim.AdamW(model.parameters(), **self.optimizer_options)

    def export(self, state: dict, path: Path, step: int) -> None:
        """Preserve native checkpoint sections and the paired preprocessing configuration."""
        parts = {key: {} for key in ("mot", "proprio_encoder")}
        for name, value in state.items():
            section, key = name.split(".", 1)
            parts[section][key] = value
        torch.save(dict(**parts, step=step, torch_dtype=str(self.policy.torch_dtype)), path / "policy.pt")
        OmegaConf.save(self.config, path / "config.yaml", resolve=True)
        shutil.copyfile(self.stats, path / "dataset_stats.json")
