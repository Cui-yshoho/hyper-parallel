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
"""Compose camera views into an explicit image canvas."""

from __future__ import annotations

import torch
from PIL import Image


class CameraCanvas:
    """Place ordered views in pixel rectangles while retaining their image representation."""

    def __init__(self, width: int, height: int, slots: list[list[int]]) -> None:
        """Describe each camera rectangle as x, y, width and height."""
        if min(width, height) < 1 or not slots:
            raise ValueError("Camera canvases require positive dimensions and at least one slot")
        for slot in slots:
            if len(slot) != 4:
                raise ValueError("Camera slots require x, y, width and height")
            x, y, slot_width, slot_height = slot
            if (min(x, y) < 0 or min(slot_width, slot_height) < 1
                    or x + slot_width > width or y + slot_height > height):
                raise ValueError("Camera slots must fit inside the canvas")
        self.width = width
        self.height = height
        self.slots = tuple(tuple(slot) for slot in slots)

    def compose_images(
        self, images: list[Image.Image | None], *, resample: Image.Resampling = Image.Resampling.LANCZOS,
    ) -> Image.Image:
        """Resize PIL views with the requested filter and retain empty slots as black.

        Args:
            images: Ordered camera images, with None for empty slots.
            resample: Native resize filter required by the processor.
        """
        if len(images) != len(self.slots):
            raise ValueError("Camera image count must match the canvas slot count")
        result = Image.new("RGB", (self.width, self.height))
        for image, (x, y, width, height) in zip(images, self.slots):
            if image is not None:
                result.paste(image.resize((width, height), resample=resample), (x, y))
        return result

    def compose_tensor_views(self, views: torch.Tensor) -> torch.Tensor:
        """Place already-resized K,T,C,H,W views without converting or quantizing pixels.

        Args:
            views: Native camera tensors ordered by the configured canvas slots.
        """
        if views.ndim != 5 or len(views) != len(self.slots):
            raise ValueError("Tensor camera views must have shape K,T,C,H,W matching the slots")
        result = views.new_zeros((*views.shape[1:3], self.height, self.width))
        for view, (x, y, width, height) in zip(views, self.slots):
            if view.shape[-2:] != (height, width):
                raise ValueError("Tensor views must be resized by their processor before canvas assembly")
            result[..., y:y + height, x:x + width] = view
        return result
