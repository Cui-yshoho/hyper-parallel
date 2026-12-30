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

"""Independent Fast-WAM training and action generation (FastWAM 7faa7110, see LICENSE.FastWAM)."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .dit import Mixture
from ..wan.encoders import MEAN, STD, TextEncoder, clean, load_vae, tokenizer


class Flow:
    """Continuous shifted noise schedule with the discrete reference weight normalizer."""

    def __init__(self, cfg):
        self.shift, self.steps = cfg.train_shift, cfg.num_train_timesteps
        grid = torch.linspace(1, 0, self.steps + 1, dtype=torch.double)[:-1]
        scores = self.score(self.shifted(grid) * self.steps)
        self.minimum = scores.min().item()
        self.scale = (scores - self.minimum).mean().item() + 1e-10

    def shifted(self, u):
        return self.shift * u / (1 + (self.shift - 1) * u)

    def score(self, t):
        return torch.exp(-2.0 * ((t - self.steps / 2) / self.steps).square())

    def sample_training_t(self, x):
        u = torch.rand((x.shape[0],), device=x.device, dtype=torch.float32)
        return (self.shifted(u) * self.steps).to(x.dtype)

    def corrupt(self, x):
        noise = torch.randn_like(x)
        t = self.sample_training_t(x)
        sigma = (t / self.steps).view(len(x), *([1] * (x.ndim - 1)))
        return (1 - sigma) * x + sigma * noise, noise - x, t

    def loss(self, error, padding, t):
        valid = (~padding).to(error.dtype)
        means = (error * valid).sum(1) / valid.sum(1).clamp(min=1.0)
        return (means * ((self.score(t.float()) - self.minimum) / self.scale)).mean()


class FastWAM(nn.Module):
    """Train both experts and the state projection on frozen visual and text features."""

    def __init__(self, cfg, device: torch.device):
        super().__init__()
        self.mot = Mixture(cfg, device)
        self.proprio_encoder = nn.Linear(cfg.proprio_dim, cfg.video_dit_config.text_dim, device="meta")
        self.train_video_scheduler = Flow(cfg.video_scheduler)
        self.train_action_scheduler = Flow(cfg.action_scheduler)

    def condition(self, context: torch.Tensor, mask: torch.Tensor,
                  proprio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Append the initial state as a trainable context token."""
        token = self.proprio_encoder(proprio.to(context).unsqueeze(1))
        return torch.cat((context, token), dim=1), F.pad(mask, (0, 1), value=True)

    def build_inputs(self, sample: dict) -> dict:
        """Align action and padding tensors with the encoded video."""
        latent = sample["latents"]
        context, mask = self.condition(sample["context"], sample["context_mask"], sample["proprio"][:, 0])
        return dict(context=context, context_mask=mask, input_latents=latent, first_frame_latents=latent[:, :, :1],
                    fuse_vae_embedding_in_latents=True, action=sample["action"].to(latent),
                    action_is_pad=sample["action_is_pad"].to(latent.device),
                    image_is_pad=sample["image_is_pad"].to(latent.device))

    def forward(self, sample: dict) -> tuple[torch.Tensor, dict]:
        """Keep the first frame clean and supervise both velocity fields."""
        inputs = self.build_inputs(sample)
        video, video_target, vt = self.train_video_scheduler.corrupt(inputs["input_latents"])
        video[:, :, :1] = inputs["first_frame_latents"]
        actions, action_target, at = self.train_action_scheduler.corrupt(inputs["action"])
        pv, pa = self.mot(video, actions, vt, at, inputs["context"], inputs["context_mask"])
        ve = F.mse_loss(pv[:, :, 1:].float(), video_target[:, :, 1:].float(), reduction="none").mean((1, 3, 4))
        ae = F.mse_loss(pa.float(), action_target.float(), reduction="none").mean(2)
        # Four input frames contribute to each supervised latent after the first frame.
        padding = inputs["image_is_pad"][:, 1:].unflatten(1, (-1, 4)).all(2)
        lv = self.train_video_scheduler.loss(ve, padding, vt)
        la = self.train_action_scheduler.loss(ae, inputs["action_is_pad"], at)
        return lv + la, dict(loss_video=lv.detach(), loss_action=la.detach())


class Policy(nn.Module):
    """Load all state strictly. The trainer registers only the two trainable submodules."""

    torch_dtype = torch.bfloat16

    def __init__(self, cfg, checkpoint: Path, wan: Path, device: torch.device):
        super().__init__()
        self.network = FastWAM(cfg, device)
        payload = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
        for key in ("mot", "proprio_encoder"):
            getattr(self.network, key).load_state_dict(payload[key], strict=True, assign=True)
        self.vae, self.vae_names = load_vae(wan)
        self.text_encoder = TextEncoder(wan)
        self.tokenizer = tokenizer(wan)
        self.max_len = cfg.tokenizer_max_len
        self.register_buffer("mean", torch.tensor(MEAN).view(1, -1, 1, 1, 1), persistent=False)
        self.register_buffer("inv_std", torch.tensor(STD).reciprocal().view(1, -1, 1, 1, 1), persistent=False)
        self.action_shift = cfg.action_scheduler.infer_shift
        self.to(device=device, dtype=self.torch_dtype).eval().requires_grad_(False)
        self.network.train().requires_grad_(True)

    @property
    def device(self):
        return self.mean.device

    @torch.no_grad()
    def encode_prompt(self, prompt):
        prompts = [prompt] if isinstance(prompt, str) else prompt
        tokens = self.tokenizer([clean(p) for p in prompts], return_tensors="pt", padding="max_length",
                                max_length=self.max_len, truncation=True, add_special_tokens=True)
        mask = tokens.attention_mask.to(self.device, dtype=torch.bool)
        context = self.text_encoder(tokens.input_ids.to(self.device), mask)
        # FastWAM attends to the zero-filled tail as well as the valid tokens.
        context.masked_fill_(~mask.unsqueeze(-1), 0)
        return context, torch.ones_like(mask)

    @torch.no_grad()
    def encode_video(self, video):
        latent = self.vae.encode(video.to(self.mean)).latent_dist.mode()
        return (latent - self.mean) * self.inv_std

    @torch.no_grad()
    def infer_action(self, prompt, input_image, action_horizon, proprio, context=None, context_mask=None,
                     num_inference_steps=20, seed=None):
        """Condition on a single observed frame. No future frames are needed for action queries."""
        if context is None:
            context, context_mask = self.encode_prompt(prompt)
        context, mask = self.network.condition(context, context_mask, proprio.reshape(1, -1))
        video = self.encode_video(input_image.reshape(1, 3, 1, *input_image.shape[-2:]))
        gen = torch.Generator().manual_seed(seed) if seed is not None else None
        actions = torch.randn((1, action_horizon, 7), generator=gen).to(video)
        u = torch.linspace(1, 0, num_inference_steps + 1, device=self.device)
        sigma = self.action_shift * u / (1 + (self.action_shift - 1) * u)
        t = (sigma[:-1] * self.network.train_action_scheduler.steps).to(video)
        for step, delta in zip(t, sigma.diff().to(video)):
            _, pred = self.network.mot(video, actions, t.new_zeros(1), step[None], context, mask)
            actions = actions + pred * delta
        return {"action": actions[0].cpu().float()}
