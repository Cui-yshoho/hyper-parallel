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
"""Camera canvas parity and differentiability."""

from unittest import TestCase

import torch
from PIL import Image

from hyper_parallel.data.embodied.camera import CameraCanvas


class TestCameraCanvas(TestCase):
    """Preserve native horizontal tensors and explicit PIL camera placement."""

    def test_horizontal_tensor_values_and_gradient(self) -> None:
        """Match native concatenation without pixel conversion or detached gradients."""
        views = torch.randn(2, 3, 3, 4, 5, dtype=torch.float64, requires_grad=True)
        canvas = CameraCanvas(10, 4, [[0, 0, 5, 4], [5, 0, 5, 4]])
        result = canvas.compose_tensor_views(views)
        torch.testing.assert_close(result, torch.cat(tuple(views.unbind(0)), dim=-1), rtol=0, atol=0)
        result.sum().backward()
        torch.testing.assert_close(views.grad, torch.ones_like(views))

    def test_pil_empty_slot_and_resize(self) -> None:
        """Retain empty camera slots and native Lanczos sampling."""
        image = Image.new("RGB", (2, 2), (255, 30, 10))
        canvas = CameraCanvas(6, 6, [[0, 0, 6, 4], [0, 4, 3, 2], [3, 4, 3, 2]])
        result = canvas.compose_images([image, image, None])
        self.assertEqual(result.getpixel((0, 0)), (255, 30, 10))
        self.assertEqual(result.getpixel((0, 5)), (255, 30, 10))
        self.assertEqual(result.getpixel((5, 5)), (0, 0, 0))
        with self.assertRaisesRegex(ValueError, "fit inside"):
            CameraCanvas(3, 3, [[2, 2, 2, 2]])
