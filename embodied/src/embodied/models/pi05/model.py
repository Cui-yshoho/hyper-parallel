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

"""π0.5 LIBERO flow matching, following OpenPI 215abfb2 and LeRobot b07adcc5."""

import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from transformers.initialization import no_init_weights

from ...data.libero import action_windows
from .network import DualGemma
from .processor import Processor


def _mask(valid, prefix):
    """Prefix tokens see one another. Action queries can also see the complete action block."""
    allowed = valid[:, :, None] & valid[:, None, :]
    allowed[:, :prefix, prefix:] = False
    return torch.where(allowed[:, None], 0., -2.3819763e38)


class PI05(nn.Module):
    """Train the action expert, its projections and time conditioning."""

    weight_prefix = "model."

    def __init__(self, config: dict, reduction: str):
        super().__init__()
        self.config = config
        if (config["type"], config["paligemma_variant"], config["action_expert_variant"]) != (
                "pi05", "gemma_2b", "gemma_300m"):
            raise ValueError("Expected π0.5 with PaliGemma 2B and the Gemma 300M action expert")
        if config["n_obs_steps"] != 1 or config.get("rtc_training_max_delay") or config.get("use_relative_actions"):
            raise ValueError("LIBERO requires single-frame observations and absolute actions without RTC")
        self.horizon = config["chunk_size"]
        self.action_dim = config["output_features"]["action"]["shape"][0]
        if (self.action_dim != 7 or config["image_resolution"] != [224, 224]
                or not 1 <= config["n_action_steps"] <= self.horizon):
            raise ValueError("Expected LIBERO 7D actions, 224px images and a valid execution horizon")
        width = config["max_action_dim"]
        self.supervised = width if reduction == "openpi" else self.action_dim
        self.paligemma_with_expert = DualGemma()
        self.shard_blocks = False
        self.action_in_proj = nn.Linear(width, 1024)
        self.action_out_proj = nn.Linear(1024, width)
        self.time_mlp_in = nn.Linear(1024, 1024)
        self.time_mlp_out = nn.Linear(1024, 1024)

    def fsdp_units(self):
        """Shard expert blocks only. Frozen language and vision parameters stay replicated."""
        return tuple(self.paligemma_with_expert.gemma_expert.model.layers) if self.shard_blocks else ()

    def train(self, mode=True):
        super().train(mode)
        self.paligemma_with_expert.paligemma.eval()
        return self

    @staticmethod
    def sample_noise(shape, device):
        return torch.normal(mean=0., std=1., size=shape, device=device, dtype=torch.float32)

    def sample_time(self, size, device):
        cfg = self.config
        time = torch.distributions.Beta(cfg["time_sampling_beta_alpha"], cfg["time_sampling_beta_beta"])
        return time.sample((size,)).to(device) * cfg.get("time_sampling_scale", .999) + cfg.get("time_sampling_offset", .001)

    def _images(self, inputs):
        images, masks = [], []
        for key in ("observation.images.image", "observation.images.image2"):
            image = inputs[key].float()
            if image.shape[-2:] != (224, 224):
                if image.size(-2) != image.size(-1):
                    raise ValueError("Expected square LIBERO camera frames")
                image = F.interpolate(image, (224, 224), mode="bilinear", align_corners=False).clamp(0, 1)
            images.append(image * 2. - 1.)
            masks.append(torch.ones(len(image), dtype=torch.bool, device=image.device))
        for _ in range(self.config["empty_cameras"]):
            images.append(torch.full_like(images[0], -1.))
            masks.append(torch.zeros_like(masks[0]))
        return images, masks

    def _prefix(self, images, masks, tokens, token_mask):
        vlm = self.paligemma_with_expert.paligemma.model
        if self.training:
            visual = [vlm.get_image_features(x).pooler_output for x in images]
        else:
            visual = vlm.get_image_features(torch.cat(images)).pooler_output.chunk(len(images))
        valid = [mask[:, None].expand(-1, x.size(1)) for x, mask in zip(visual, masks, strict=True)]
        text = vlm.language_model.embed_tokens(tokens)
        return torch.cat((*visual, text), 1), torch.cat((*valid, token_mask), 1)

    def _condition(self, time):
        lo, hi = self.config["min_period"], self.config["max_period"]
        fraction = torch.linspace(0., 1., self.time_mlp_in.in_features // 2, device=time.device, dtype=torch.float64)
        phase = time[:, None] * (1. / (lo * (hi / lo) ** fraction) * 2 * math.pi)
        embed = torch.cat((phase.sin(), phase.cos()), dim=-1).to(time.dtype)
        return F.silu(self.time_mlp_out(F.silu(self.time_mlp_in(embed))))

    def flow_loss(self, images, masks, tokens, token_mask, actions, noise, time):
        """Replay a given flow draw for either 7-D or padded 32-D supervision."""
        t = time[:, None, None]
        noisy = t * noise + (1 - t) * actions
        prefix, valid = self._prefix(images, masks, tokens, token_mask)
        valid = F.pad(valid, (0, actions.size(1)), value=True)
        hidden = self.paligemma_with_expert(prefix, self.action_in_proj(noisy), self._condition(time),
                                            _mask(valid, prefix.size(1)), valid.cumsum(1) - 1)
        error = F.mse_loss(noise - actions, self.action_out_proj(hidden.float()), reduction="none")
        return error[..., :self.supervised].mean()

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        images, masks = self._images(inputs)
        if inputs["action"].shape[1:] != (self.horizon, self.action_dim):
            raise ValueError("Expected complete π0.5 action windows")
        actions = F.pad(inputs["action"], (0, self.action_in_proj.in_features - self.action_dim))
        noise = self.sample_noise(actions.shape, actions.device)
        time = self.sample_time(len(actions), actions.device)
        return self.flow_loss(images, masks, inputs["observation.language.tokens"],
                              inputs["observation.language.attention_mask"], actions, noise, time), {}

    @torch.no_grad()
    def predict_action_chunk(self, inputs: dict, *, noise=None) -> torch.Tensor:
        """Prefill the frozen prefix once, then integrate velocity from noise to actions."""
        self.eval()
        tokens = inputs["observation.language.tokens"]
        if noise is None:
            noise = self.sample_noise((len(tokens), self.horizon, self.action_in_proj.in_features), tokens.device)
        prefix, valid = self._prefix(*self._images(inputs), tokens, inputs["observation.language.attention_mask"])
        dual = self.paligemma_with_expert
        cache = dual.paligemma.model.language_model(inputs_embeds=prefix, position_ids=valid.cumsum(1) - 1,
                                                   attention_mask=_mask(valid, valid.size(1)), use_cache=True)
        valid = F.pad(valid, (0, self.horizon), value=True)
        mask = _mask(valid, prefix.size(1))[:, :, -self.horizon:]
        positions = valid.cumsum(1)[:, -self.horizon:] - 1
        steps = self.config["num_inference_steps"]
        x = noise
        for step in range(steps):
            time = x.new_full((len(x),), 1. + step * (-1. / steps))
            hidden = dual(None, self.action_in_proj(x), self._condition(time), mask, positions, cache.past_key_values)
            x = x + (-1. / steps) * self.action_out_proj(hidden)
        return x[..., :self.action_dim]


def load_policy(path: Path, reduction: str = "lerobot") -> PI05:
    """Convert OpenPI vision keys and restore the tied embedding before strict loading."""
    config = json.loads((path / "config.json").read_text())
    with no_init_weights():
        model = PI05(config, reduction)
    weights = load_file(path / "model.safetensors")
    state = {n.removeprefix("model.").replace(".vision_tower.vision_model.", ".vision_tower."): t
             for n, t in weights.items()}
    if len(state) != len(weights):
        raise ValueError("Ambiguous π0.5 checkpoint keys")
    head = "paligemma_with_expert.paligemma."
    embedding = head + "model.language_model.embed_tokens.weight"
    tied = state[head + "lm_head.weight"]
    if embedding in state and not torch.equal(state[embedding], tied):
        raise ValueError("Inconsistent PaliGemma embedding and LM head")
    state[embedding] = tied
    model.load_state_dict(state, strict=True)
    return model


class Recipe:
    """Build the LIBERO processor and train the expert with fixed-length supervision."""

    count_name = "action_steps"

    def __init__(self, cfg: dict, device: torch.device):
        self.device = device
        args = cfg["model_args"]
        self.model = load_policy(Path(cfg["pretrained"]), args["loss_reduction"]).to(device).train()
        self.model.shard_blocks = args["shard_blocks"]
        self.model.paligemma_with_expert.activation_checkpointing = args["activation_checkpointing"]
        root = Path(cfg["data"]["path"])
        self.dataset = action_windows(root, self.model.horizon)
        stats = json.loads((root / "meta/pi05_stats.json").read_text())
        self.pre = Processor(Path(args["tokenizer_path"]), stats, self.model.config["tokenizer_max_length"])

    def host_batch(self, samples: list) -> tuple[dict, int]:
        inputs = self.pre(torch.utils.data.default_collate(samples))
        return inputs, inputs["action"].shape[0] * inputs["action"].shape[1]

    def batch(self, samples: list) -> tuple[dict, int]:
        inputs, count = self.host_batch(samples)
        return {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in inputs.items()}, count

    def optimizer(self, model):
        params = [p for p in model.parameters() if p.requires_grad]
        return torch.optim.AdamW(params, lr=2.5e-5, betas=(0.9, 0.95), weight_decay=0.01, foreach=False)

    def export(self, state: dict, path: Path, step: int) -> None:
        """Serialize the native checkpoint keys and keep the tokenizer portable."""
        config = dict(self.model.config, device="cpu", train_expert_only=True, dtype="float32",
                      compile_model=False, gradient_checkpointing=False, text_tokenizer_name="tokenizer")
        (path / "config.json").write_text(json.dumps(config, indent=2))
        weights = {"model." + name: tensor for name, tensor in state.items()}
        key = "model.paligemma_with_expert.paligemma.lm_head.weight"
        weights[key] = weights[key].clone()
        save_file(weights, path / "model.safetensors")
        self.pre.save(path, config)
