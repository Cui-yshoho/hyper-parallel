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

"""Adapt exported Fast-WAM and OpenWAM policies to the shared LIBERO rollout."""

from collections import deque
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ..data.camera import CameraCanvas
from ..data.trajectory import TrajectoryWindow


def eef_state(robot):
    """Convert the measured finger spacing and xyzw orientation to OpenWAM's EEF10."""
    from scipy.spatial.transform import Rotation

    eef = robot["eef"]
    fingers = robot["gripper"]["qpos"]
    opening = np.clip(2 * (fingers[0] - fingers[1]) / 0.08 - 1, -1, 1)
    columns = Rotation.from_quat(eef["quat"]).as_matrix()[:, :2].T.flatten()
    return np.concatenate([eef["pos"], columns, [opening]]).astype(np.float32)


def controller_actions(raw):
    """Recover the two rotation columns and invert the open-scale gripper exactly once."""
    from scipy.spatial.transform import Rotation

    if raw.ndim != 2 or raw.shape[1] != 10 or not np.isfinite(raw).all():
        raise ValueError("Expected finite native EEF10 actions")
    first, second = raw[:, 3:6].astype(float), raw[:, 6:9].astype(float)
    third = np.cross(first, second)
    for vector in (first, third):
        norm = np.linalg.norm(vector, axis=1, keepdims=True)
        if (norm < 1e-8).any():
            raise ValueError("Degenerate 6-D rotation")
        vector /= norm
    matrices = np.stack([first, np.cross(third, first), third], axis=-1)
    rotation = Rotation.from_matrix(matrices).as_rotvec()
    result = np.concatenate([raw[:, :3], rotation, -raw[:, 9:]], axis=1)
    return np.clip(result, -1, 1).astype(np.float32)


def execution_prefix(chunk, horizon, *, gripper_vote=False):
    """Optionally hold one gripper decision for the executed prefix, leaving arm commands intact."""
    if not 1 <= horizon <= len(chunk):
        raise ValueError("Invalid action prefix length")
    prefix = np.asarray(chunk[:horizon], dtype=np.float32)
    if prefix.shape != (horizon, 7) or not np.isfinite(prefix).all():
        raise ValueError("Invalid controller actions")
    if gripper_vote:
        prefix = prefix.copy()
        prefix[:, -1] = np.sign(prefix[:, -1].mean())
    return prefix


def load_service_architecture(path: Path) -> tuple:
    """Optional upstream deployment backend, outside standalone training and export."""
    from accelerate import init_empty_weights
    from openwam.train.utils.checkpointing import find_latest_weights
    from openwam.train.utils.ckpt_model_loader import build_architecture_from_ckpt_dir

    with init_empty_weights():
        _, net, cfg = build_architecture_from_ckpt_dir(str(path), weights_required=False)
    if cfg.get("edge_action_positions", False):
        from ..models.cosmos3_edge.position import enable_action_positions

        enable_action_positions(net)
    net.load_checkpoint(find_latest_weights(run_dir=str(path)), strict=True)
    if any(p.is_meta for p in net.parameters()):
        raise ValueError("Incomplete OpenWAM checkpoint")
    return net, cfg


class WamPolicy:
    """Execute one prefix at a time and discard all queued actions on reset."""

    def __init__(self, model, path, device, steps=10, *, gripper_vote=False):
        self.queue = deque()
        self.gripper_vote = gripper_vote
        self.device = device
        self.steps = steps
        self.cache = {}
        self.fast = model == "fastwam"
        if self.fast:
            from ..models.fastwam.model import load_export

            wan = Path(os.environ["ASSET_ROOT"]) / "hf_weights/Wan2.2-TI2V-5B"
            self.net, self.processor, _ = load_export(path, wan, device)
            self.canvas = CameraCanvas(448, 224, [[0, 0, 224, 224], [224, 0, 224, 224]])
            self.horizon = 10
        elif model in ("openwam_alpha", "cosmos3_edge"):
            self.net, _ = load_service_architecture(path)
            self.net.set_dtype_device(dtype=torch.bfloat16, device=device)
            self.net.eval()
            self.net.init_training_schedulers()
            stats = np.load(path / "libero_normalization_stats.npy", allow_pickle=True).item()
            self.state = TrajectoryWindow._load_stats(stats["eef_state"], 10)
            self.action = TrajectoryWindow._load_stats(stats["eef"], 10)
            self.canvas = CameraCanvas(320, 384, [[0, 0, 320, 256], [0, 256, 160, 128], [160, 256, 160, 128]])
            self.horizon = 32
        else:
            raise ValueError(f"Unsupported WAM policy {model}")

    def reset(self):
        self.queue.clear()

    def close(self):
        self.cache.clear()
        self.reset()

    def _fast_chunk(self, views, state, instruction):
        if instruction not in self.cache:
            prompt = "A video recorded from a robot's point of view executing the following instruction: "
            self.cache[instruction] = self.net.encode_prompt(prompt + instruction)
        context, mask = self.cache[instruction]
        image = self.canvas.compose_images(views, resample=Image.Resampling.BILINEAR)
        pixels = torch.tensor(np.asarray(image)).permute(2, 0, 1).to(device=self.device, dtype=self.net.torch_dtype)
        proprio = self.processor.state(torch.as_tensor(state).unsqueeze(0))
        result = self.net.infer_action(prompt=None, context=context, context_mask=mask,
                                       input_image=pixels * (2 / 255) - 1, action_horizon=32,
                                       proprio=proprio, seed=42, num_inference_steps=self.steps)
        normalizer = self.processor.action
        actions = normalizer.backward(result["action"].float().cpu().unsqueeze(0))[0].numpy()
        actions[:, -1] = np.sign(1 - 2 * actions[:, -1])
        return actions

    def _open_chunk(self, views, robot, instruction):
        from openwam.deploy.denoise_schedule import make_schedule

        state = eef_state(robot)
        lower, scale = self.state
        proprio = torch.zeros(80)
        proprio[:10] = torch.from_numpy(np.clip(2 * (state - lower) / scale - 1, -1, 1))
        proprio[3:9] = torch.from_numpy(state[3:9])
        schedule = make_schedule("sync", video_scheduler=self.net.video_scheduler,
                                 action_scheduler=self.net.action_scheduler, num_steps=self.steps,
                                 shift_video=self.net.video_backbone.shift_video)
        result = self.net.generate(schedule, instruction, first_frame_image=[self.canvas.compose_images([*views, None])],
                                   num_frames=9, action_num_frames=33, height=384, width=320, seed=42, tiled=False,
                                   decode_video=False, num_inference_steps=self.steps, prompt_embed_cache=self.cache,
                                   proprio=proprio, active_action_mask=torch.arange(80) < 10)
        actions = result["actions"][:, :10]
        lower, scale = self.action
        raw = (actions + 1) * 0.5 * scale + lower
        raw[:, 3:9] = actions[:, 3:9]
        return controller_actions(raw)

    @torch.no_grad()
    def act(self, observation, instruction):
        from lerobot.sim.integrations.libero import canonical_observation

        if not self.queue:
            obs = canonical_observation(observation)
            views = [Image.fromarray(obs[f"observation.images.{key}"]) for key in ("image", "wrist_image")]
            if self.fast:
                chunk = self._fast_chunk(views, obs["observation.state"], instruction)
            else:
                chunk = self._open_chunk(views, observation["robot_state"], instruction)
            if chunk.shape != (32, 7) or not np.isfinite(chunk).all():
                raise ValueError("Expected 32 finite controller actions")
            self.queue.extend(execution_prefix(chunk, self.horizon, gripper_vote=self.gripper_vote))
        return self.queue.popleft()
