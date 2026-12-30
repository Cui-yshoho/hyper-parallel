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


"""Discrete OpenWAM flow matching and first-frame supervision, following OpenWAM 74457862."""

import torch
from torch import nn
from torch.nn import functional as F


class Schedule:
    """Sample shifted timesteps on CPU and draw each modality's noise on its device."""

    def __init__(self, shift):
        grid = torch.linspace(1, 0, 1001)[:-1]
        self.sigmas = shift * grid / (1 + (shift - 1) * grid)
        self.timesteps = self.sigmas * 1000
        scores = torch.exp(-2 * ((self.timesteps - 500) / 1000).square())
        scores = scores - scores.min()
        self.weights = scores * (1000 / scores.sum())

    def corrupt(self, x):
        index = torch.randint(0, 1000, (len(x),))
        sigma = self.sigmas[index].to(x).view(len(x), *([1] * (x.ndim - 1)))
        noise = torch.randn_like(x)
        return (1 - sigma) * x + sigma * noise, noise - x, self.timesteps[index].to(x), self.weights[index].to(x.device)


def masked_loss(error, padding, weight):
    valid = (~padding).float()
    dims = tuple(range(1, valid.ndim))
    loss = (error * valid).sum(dims) / valid.sum(dims).clamp(min=1)
    return (loss * weight).mean()


class JointFlow(nn.Module):
    """The video backbone supplies its own frozen text and video conditioning."""

    def __init__(self, video_shift, action_shift):
        super().__init__()
        self.video_scheduler = Schedule(video_shift)
        self.action_scheduler = Schedule(action_shift)

    @torch.no_grad()
    def prepare_inputs(self, batch):
        encoded = self.video_backbone.encode(batch)
        latent = encoded["input_latents"]

        def stack(key):
            return torch.stack([torch.as_tensor(item[key]) for item in batch]).to(latent.device)

        # A latent beyond the clean first frame is padded only when all four source frames are.
        video_pad = (~stack("video_mask"))[:, 1:].unflatten(1, (-1, 4)).all(-1)
        return dict(**encoded, height=384, width=320, num_frames=9, first_frame_latents=latent[:, :, :1].clone(),
                    actions=stack("action").to(latent), proprio=stack("proprio").squeeze(1).to(latent),
                    proprio_mask=stack("proprio_mask"), action_is_pad=~stack("action_mask"), video_is_pad=video_pad,
                    latents=None, cfg_scale=1, cfg_merge=False, tiled=False, use_gradient_checkpointing=True,
                    use_gradient_checkpointing_offload=False, max_timestep_boundary=1.0, min_timestep_boundary=0.0)


class JointWAM(nn.Module):
    """Train either the dual-expert or single-system predictor with the same masked flows."""

    def __init__(self, architecture, options: dict):
        super().__init__()
        self.architecture = architecture
        self.video_weight = options["video_weight"]
        self.action_weight = options["action_weight"]

    def clip_parameters(self) -> list[nn.Parameter]:
        """Match OpenWAMTrainer's action-first optimizer order for the finite-precision norm."""
        net = self.architecture
        groups = [net.action_backbone, net.video_backbone]
        groups.extend(child for name, child in net.named_children()
                      if name not in ("action_backbone", "video_backbone"))
        return [p for group in groups for p in group.parameters() if p.requires_grad]

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        """Corrupt video and actions independently and weight each supervised loss once."""
        conditions = inputs.copy()
        net = self.architecture
        video, vt, t, vw = net.video_scheduler.corrupt(conditions.pop("input_latents"))
        video[:, :, :1] = conditions.pop("first_frame_latents")
        actions = conditions.pop("actions")
        action_pad = conditions.pop("action_is_pad")
        video_pad = conditions.pop("video_is_pad")
        if self.action_weight:
            action, at, u, aw = net.action_scheduler.corrupt(actions)
        else:
            action = u = None
        pv, pa = net(video, action, t, u, **conditions)
        ve = F.mse_loss(pv[:, :, 1:].float(), vt[:, :, 1:].float(), reduction="none").mean((1, 3, 4))
        lv = masked_loss(ve, video_pad, vw) * self.video_weight
        la = lv.new_zeros(())
        if self.action_weight:
            ae = F.mse_loss(pa.float(), at.float(), reduction="none")
            la = masked_loss(ae, action_pad, aw) * self.action_weight
        return (lv + la if self.video_weight else la), dict(loss_video=lv.detach(), loss_action=la.detach())
