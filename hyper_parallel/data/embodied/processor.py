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
"""Native policy processors and action windows for trajectory data."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch import nn

from hyper_parallel.models.embodied import load_lerobot_policy_config
from hyper_parallel.data.embodied.camera import CameraCanvas
from hyper_parallel.data.embodied.trajectory import regular_frame_offsets
from hyper_parallel.trainer.config.resolver import import_target


def build_policy_frame_offsets(checkpoint: str, **config_options: Any) -> dict[str, list[int]]:
    """Read the action window requested by a registered policy in source frames.

    Args:
        checkpoint: Local policy checkpoint directory.
        config_options: Native policy configuration overrides.
    """
    return {"action": load_lerobot_policy_config(checkpoint, **config_options).action_delta_indices}


def build_policy_processors(
    config: Any, *, stats_file: str | Path | None = None, dataset_meta: Any = None,
    pretrained_path: str | None = None, preprocessor_overrides: dict[str, Any] | None = None,
    rename_map: dict[str, str] | None = None,
) -> tuple[Any, Any]:
    """Build native input and action pipelines using explicit or attached statistics.

    Args:
        config: Native policy configuration.
        stats_file: Optional local normalization statistics.
        dataset_meta: Optional reader metadata containing statistics.
        pretrained_path: Optional saved processor directory.
        preprocessor_overrides: Native processor step overrides.
        rename_map: Observation keys renamed before native input processing.
    """
    # Processor construction is needed only for LeRobot-backed input pipelines.
    from lerobot.policies.factory import make_pre_post_processors  # pylint: disable=import-outside-toplevel

    stats = dataset_meta.stats if dataset_meta is not None else None
    if stats_file is not None:
        with Path(stats_file).open(encoding="utf-8") as stream:
            stats = json.load(stream)
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=config, pretrained_path=pretrained_path, dataset_stats=stats, dataset_meta=dataset_meta,
        preprocessor_overrides=preprocessor_overrides,
    )
    if rename_map:
        # Use LeRobot's native rename step so exported pipelines preserve field semantics.
        from lerobot.processor.rename_processor import (  # pylint: disable=import-outside-toplevel
            RenameObservationsProcessorStep,
        )

        preprocessor.steps = [RenameObservationsProcessorStep(rename_map=rename_map), *preprocessor.steps]
    return preprocessor, postprocessor


def build_policy_processor(model: nn.Module, **options: Any) -> Any:
    """Build the input pipeline for a loaded policy and its dataset metadata.

    Args:
        model: Training model owning the native policy.
        options: Native processor construction options.
    """
    config = model.policy.config
    metadata = getattr(config, "_runtime_dataset_meta", None)
    return build_policy_processors(config, dataset_meta=metadata, **options)[0]


class VideoActionProcessor:
    """Connect trajectory windows to a native grouped image/action/state processor."""

    def __init__(
        self, processor: Any, frame_offsets: dict[str, list[int]], camera_canvas: CameraCanvas,
        prompt_template: str = "{task}",
    ) -> None:
        """Bind native preprocessing, reader windows and the model's camera canvas."""
        self.processor = processor
        self.frame_offsets = frame_offsets
        self.camera_canvas = camera_canvas
        self.prompt_template = prompt_template
        self.camera_names = tuple(camera["key"] for camera in processor.shape_meta["images"])
        if len(self.camera_names) != len(camera_canvas.slots):
            raise ValueError("Native processor cameras must match the configured canvas")

    def bind(self, dataset_root: Path) -> Callable[[dict[str, Any]], list[dict[str, Any]]]:
        """Expose the mapping transform consumed by the shared dataset reader.

        Args:
            dataset_root: Local dataset directory, already resolved by this processor.
        """
        del dataset_root
        return self

    def _group(self, values: torch.Tensor, field: str) -> dict[str, torch.Tensor]:
        """Partition a flat reader vector using the native processor's feature metadata."""
        features = self.processor.shape_meta[field]
        widths = [int(feature["raw_shape"]) for feature in features]
        if not widths or min(widths) < 1 or sum(widths) != values.shape[-1]:
            raise ValueError(f"Reader {field} width differs from the native processor metadata")
        return {feature["key"]: value for feature, value in zip(features, values.split(widths, dim=-1))}

    def __call__(self, sample: dict[str, Any]) -> list[dict[str, Any]]:
        """Preserve native normalization and padding while assembling a video/action sample."""
        inputs = self.processor.preprocess({
            "task": sample["task"], "idx": int(sample["index"]),
            "images": {name: sample[f"observation.images.{name}"] for name in self.camera_names},
            "action": self._group(sample["action"].clone(), "action"),
            "state": self._group(sample["observation.state"], "state"),
            "action_is_pad": sample["action_is_pad"], "state_is_pad": sample["observation.state_is_pad"],
            "image_is_pad": sample[f"observation.images.{self.camera_names[0]}_is_pad"],
        })
        frames = self.camera_canvas.compose_tensor_views(inputs["pixel_values"])
        return [{
            "video": frames.permute(1, 0, 2, 3).mul(2).sub(1), "action": inputs["action"],
            "proprio": inputs["proprio"][:-1],
            "prompt": self.prompt_template.format(task=inputs["instruction"]),
            "action_is_pad": inputs["action_is_pad"], "image_is_pad": inputs["image_is_pad"],
        }]


def build_video_action_processor(
    data_config: str, stats_file: str, stats_loader: str, camera_canvas: CameraCanvas,
    prompt_template: str = "{task}", *, training: bool = True,
) -> VideoActionProcessor:
    """Build a native processor from a trajectory config with action/video sampling rates.

    Args:
        data_config: Native trajectory configuration YAML.
        stats_file: Local normalization statistics.
        stats_loader: Import path of the native statistics decoder.
        camera_canvas: Explicit output camera placement.
        prompt_template: Prompt format containing the task placeholder.
        training: Select native training or inference transforms.
    """
    # Native YAML processor construction and statistics decoding are optional dependencies.
    from hydra.utils import instantiate  # pylint: disable=import-outside-toplevel
    from omegaconf import OmegaConf  # pylint: disable=import-outside-toplevel

    config = OmegaConf.create({"data": OmegaConf.load(data_config)}).data.train
    if config.skip_padding_as_possible and training:
        raise ValueError("Shared trajectory windows preserve the reader's original sample anchor")
    frames = int(config.num_frames)
    stride = int(config.global_sample_stride)
    ratio = int(config.action_video_freq_ratio)
    if frames < 2 or min(stride, ratio) < 1:
        raise ValueError("Video/action windows require at least two frames and positive sampling strides")
    video_steps = len(range(0, frames, ratio))
    frame_offsets = regular_frame_offsets({
        "action": (frames - 1, stride), "observation.state": (frames, stride),
        **{f"observation.images.{camera.key}": (video_steps, ratio * stride) for camera in config.shape_meta.images},
    })
    processor = instantiate(config.processor, num_image_steps=video_steps)
    processor = processor.train() if training else processor.eval()
    decode_stats = import_target(stats_loader, location="stats_loader")
    processor.set_normalizer_from_stats(decode_stats(stats_file))
    return VideoActionProcessor(processor, frame_offsets, camera_canvas, prompt_template)
