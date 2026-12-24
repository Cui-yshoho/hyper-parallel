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
from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from hydra.utils import instantiate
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


def load_processor(config, stats: Path, *, training=True):
    """Rebuild the matching native preprocessor for training or exported policies."""
    processor = instantiate(config.processor, num_image_steps=9)
    processor = processor.train() if training else processor.eval()
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(stats)))
    return processor


def prepare(sample: dict, processor) -> dict:
    """Preserve native delta padding, normalization, camera order and text template."""
    mask = sample["observation.images.image_is_pad"]
    if not torch.equal(mask, sample["observation.images.wrist_image_is_pad"]):
        raise ValueError("FastWAM camera padding differs")
    item = processor.preprocess({
        "task": sample["task"], "idx": int(sample["index"]),
        "images": {name: sample[f"observation.images.{name}"] for name in ("image", "wrist_image")},
        "action": {"default": sample["action"].clone()}, "state": {"default": sample["observation.state"]},
        "action_is_pad": sample["action_is_pad"], "state_is_pad": sample["observation.state_is_pad"],
        "image_is_pad": mask,
    })
    canvas = CameraCanvas(448, 224, [[0, 0, 224, 224], [224, 0, 224, 224]])
    frames = canvas.compose_tensor_views(item["pixel_values"])
    return {
        "video": frames.permute(1, 0, 2, 3).mul(2).sub(1), "action": item["action"],
        "proprio": item["proprio"][:-1], "action_is_pad": item["action_is_pad"], "image_is_pad": mask,
        "prompt": "A video recorded from a robot's point of view executing the following instruction: "
                  + item["instruction"],
    }
