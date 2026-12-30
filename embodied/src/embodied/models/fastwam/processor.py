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


"""FastWAM's two-camera LIBERO processor with LeRobot v3 windows."""

import json
from pathlib import Path

import torch
from torchvision.transforms import Resize
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from ...data.camera import CameraCanvas


def build_dataset(root: Path, config):
    """Take 32 actions, 33 states and two synchronized 9-frame streams."""
    fps = json.loads((root / "meta/info.json").read_text())["fps"]
    if (config.num_frames, config.global_sample_stride, config.action_video_freq_ratio) != (33, 1, 4):
        raise ValueError("Expected the upstream LIBERO 33-frame FastWAM recipe")
    offsets = {"action": range(32), "observation.state": range(33),
               "observation.images.image": range(0, 33, 4), "observation.images.wrist_image": range(0, 33, 4)}
    times = {k: [i / fps for i in values] for k, values in offsets.items()}
    return LeRobotDataset("nvidia/LIBERO_LeRobot_v3", root=root, delta_timestamps=times,
                          video_backend="pyav", return_uint8=True)


class MinMax:
    """LIBERO global statistics, with the upstream near-constant range fallback."""

    def __init__(self, values, width):
        low, high = (torch.tensor(values["default"]["global_" + k], dtype=torch.float32) for k in ("min", "max"))
        if (low.shape != (width,) or high.shape != low.shape
                or not torch.all(torch.isfinite(high - low) & (high >= low))):
            raise ValueError("Invalid FastWAM normalization statistics")
        span = high - low
        self.scale = 2.0 / span.masked_fill(span < 1e-4, 2.0)
        self.offset = torch.where(span < 1e-4, -low, -1.0 - self.scale * low)

    def __call__(self, x):
        return (x * self.scale + self.offset).clamp(-5.0, 5.0)

    def backward(self, x):
        return (x - self.offset) / self.scale


def unit_float(x):
    """Convert uint8 LeRobot observations before the antialiased resize."""
    if x.dtype != torch.uint8:
        raise ValueError("FastWAM expects uint8 camera frames")
    return x.float() / 255.0


class Processor:
    """The two-camera recipe uses the same deterministic transforms at train and evaluation time."""

    def __init__(self, stats):
        self.action = MinMax(stats["action"], 7)
        self.state = MinMax(stats["state"], 8)
        self.train_transforms = (unit_float, Resize((224, 224)))
        self.canvas = CameraCanvas(448, 224, [[0, 0, 224, 224], [224, 0, 224, 224]])

    def view(self, images):
        for transform in self.train_transforms:
            images = transform(images)
        return images


def load_processor(config, stats: Path, *, training=True):
    """Validate the observation contract of old and current LIBERO exports."""
    if (config.processor.action_output_dim, config.processor.proprio_output_dim) != (7, 8):
        raise ValueError("Expected seven actions and eight state coordinates")
    return Processor(json.loads(stats.read_text(encoding="utf-8")))


def prepare(sample: dict, processor) -> dict:
    """Preserve camera order and the absolute gripper coordinate on padded rows."""
    mask = sample["observation.images.image_is_pad"]
    if not torch.equal(mask, sample["observation.images.wrist_image_is_pad"]):
        raise ValueError("FastWAM camera padding differs")
    views = [processor.view(sample[f"observation.images.{k}"]) for k in ("image", "wrist_image")]
    frames = processor.canvas.compose_tensor_views(torch.stack(views))
    action = sample["action"].clone()
    action[sample["action_is_pad"], :6] = 0.0
    return {
        "video": frames.permute(1, 0, 2, 3).mul(2).sub(1), "action": processor.action(action),
        "proprio": processor.state(sample["observation.state"])[:-1], "action_is_pad": sample["action_is_pad"],
        "image_is_pad": mask,
        "prompt": "A video recorded from a robot's point of view executing the following instruction: "
                  + sample["task"].split("@", 1)[-1],
    }
