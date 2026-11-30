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
"""Native video/action inference preserves pixels, normalization and gripper commands."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import numpy as np
import torch
from PIL import Image

from hyper_parallel.data.embodied.camera import CameraCanvas
from hyper_parallel.data.embodied.processor import VideoActionProcessor
from hyper_parallel.evaluation.video_action import VideoActionPredictor


class TestVideoActionPrediction(TestCase):
    """Compare shared input assembly with the previous horizontal native inference path."""

    def test_native_inputs_and_decoded_actions_match(self) -> None:
        """Retain bilinear RGB resize, BF16 scaling, native state transforms and signed gripper."""
        generator = np.random.default_rng(42)
        canonical = {
            "observation.images.image": generator.integers(0, 256, (48, 64, 3), dtype=np.uint8),
            "observation.images.wrist_image": generator.integers(0, 256, (64, 48, 3), dtype=np.uint8),
            "observation.state": generator.standard_normal(8).astype(np.float32),
        }
        native = SimpleNamespace(
            shape_meta={"images": [{"key": "image"}, {"key": "wrist_image"}],
                        "action": [{"key": "default"}], "state": [{"key": "default"}]},
            action_state_transform=Mock(side_effect=lambda state: state),
            normalizer=SimpleNamespace(forward=Mock(side_effect=lambda state: state),
                                       normalizers={"action": {"default": SimpleNamespace(backward=lambda x: x * 2)}}),
        )
        inputs = VideoActionProcessor(native, {"action": list(range(32))},
                                      CameraCanvas(448, 224, [[0, 0, 224, 224], [224, 0, 224, 224]]),
                                      prompt_template="Task {task}")
        prediction = torch.linspace(-1, 1, 32 * 7).reshape(32, 7)
        policy = SimpleNamespace(device=torch.device("cpu"), torch_dtype=torch.bfloat16,
                                 infer_action=Mock(return_value={"action": prediction.clone()}))
        options = {"num_inference_steps": 10, "seed": 42, "rand_device": "cpu", "compile_action_infer": False}
        predictor = VideoActionPredictor(policy, inputs, lambda observation: observation,
                                         inference_options=options, gripper_index=-1)
        actual = predictor.predict_actions(canonical, "move")
        views = [np.asarray(Image.fromarray(canonical[f"observation.images.{name}"]).resize(
            (224, 224), resample=Image.Resampling.BILINEAR)) for name in inputs.camera_names]
        expected_image = torch.from_numpy(np.concatenate(views, axis=1)).permute(2, 0, 1).unsqueeze(0)
        expected_image = expected_image.to(dtype=torch.bfloat16) * (2.0 / 255.0) - 1.0
        call = policy.infer_action.call_args.kwargs
        torch.testing.assert_close(call["input_image"], expected_image, rtol=0, atol=0)
        torch.testing.assert_close(call["proprio"], torch.from_numpy(canonical["observation.state"])[None])
        self.assertEqual(call["prompt"], "Task move")
        self.assertEqual(call["action_horizon"], 32)
        self.assertTrue(all(call[key] == value for key, value in options.items()))
        expected = (prediction * 2).numpy()
        expected[:, -1] = np.sign(-(expected[:, -1] * 2 - 1))
        np.testing.assert_array_equal(actual, expected)
        self.assertTrue(torch.equal(policy.infer_action.return_value["action"], prediction))
