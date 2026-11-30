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
"""Native video/action inference using shared trajectory processor metadata."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from PIL import Image

from hyper_parallel.data.embodied.processor import VideoActionProcessor
from hyper_parallel.trainer.config.resolver import import_target
from hyper_parallel.trainer.config.target import Target


class VideoActionPredictor:
    """Encode canonical cameras and state, then decode a native action chunk."""

    def __init__(
        self, policy: torch.nn.Module, processor: VideoActionProcessor, canonicalizer: Any, *,
        inference_options: dict[str, Any], gripper_index: int | None = None,
        gripper_scale: float = 2.0, gripper_offset: float = -1.0,
    ) -> None:
        """Bind native inference and normalization with explicit gripper conversion."""
        self.policy = policy
        self.inputs = processor
        self.processor = processor.processor
        self.canonicalizer = canonicalizer
        self.inference_options = dict(inference_options)
        self.action_horizon = len(processor.frame_offsets["action"])
        self.gripper_index = gripper_index
        self.gripper_scale = gripper_scale
        self.gripper_offset = gripper_offset
        self.state_key, = (value["key"] for value in self.processor.shape_meta["state"])
        self.action_key, = (value["key"] for value in self.processor.shape_meta["action"])

    def reset(self) -> None:
        """Expose the stateless native chunk predictor's episode boundary."""

    @torch.no_grad()
    def predict_actions(self, observation: dict[str, Any], instruction: str) -> np.ndarray:
        """Infer one chunk using native state processing and action denormalization.

        Args:
            observation: Current simulator observation.
            instruction: Task instruction.
        """
        canonical = self.canonicalizer(observation)
        cameras = [Image.fromarray(canonical[f"observation.images.{name}"]) for name in self.inputs.camera_names]
        image = self.inputs.camera_canvas.compose_images(cameras, resample=Image.Resampling.BILINEAR)
        image = torch.from_numpy(np.array(image)).permute(2, 0, 1).unsqueeze(0)
        image = image.to(device=self.policy.device, dtype=self.policy.torch_dtype) * (2.0 / 255.0) - 1.0
        state = {"state": {self.state_key: torch.from_numpy(canonical["observation.state"]).unsqueeze(0)}}
        state = self.processor.normalizer.forward(self.processor.action_state_transform(state))
        prediction = self.policy.infer_action(
            prompt=self.inputs.prompt_template.format(task=instruction), input_image=image,
            action_horizon=self.action_horizon, proprio=state["state"][self.state_key], **self.inference_options,
        )
        normalizer = self.processor.normalizer.normalizers["action"][self.action_key]
        action = normalizer.backward(prediction["action"].to(device="cpu", dtype=torch.float32).unsqueeze(0))[0]
        action = action.detach().numpy().copy()
        if self.gripper_index is not None:
            values = action[:, self.gripper_index] * self.gripper_scale + self.gripper_offset
            action[:, self.gripper_index] = np.sign(-values)
        return action

    def close(self) -> None:
        """Complete the local native predictor lifecycle."""


def build_video_action_predictor(
    loader: Target, processor: VideoActionProcessor, device: str, *, canonicalizer: str,
    inference_options: dict[str, Any], gripper_index: int | None = None,
    gripper_scale: float = 2.0, gripper_offset: float = -1.0,
) -> VideoActionPredictor:
    """Restore a native policy with configured public input processing.

    Args:
        loader: Deferred native policy checkpoint loader.
        processor: Shared trajectory processor containing camera and feature metadata.
        device: Native inference device.
        canonicalizer: Import path of the simulator's canonical observation function.
        inference_options: Native inference sampler options.
        gripper_index: Optional action coordinate converted to a signed controller command.
        gripper_scale: Scale applied before signed gripper conversion.
        gripper_offset: Offset applied before signed gripper conversion.
    """
    policy = loader.build(device=torch.device(device)).policy.eval()
    return VideoActionPredictor(
        policy, processor, import_target(canonicalizer, location="policy.canonicalizer"),
        inference_options=inference_options, gripper_index=gripper_index,
        gripper_scale=gripper_scale, gripper_offset=gripper_offset,
    )
