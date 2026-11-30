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
"""Shared action chunk execution and declarative observation mapping."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from hyper_parallel.evaluation.policy import ActionChunkPolicy, ObservationMappedPolicy
from hyper_parallel.trainer.config.target import Target


class TestPolicyComposition(TestCase):
    """Keep queue and mapping behavior independent of a model implementation."""

    def test_action_prefix_replanning_reset_and_cleanup(self) -> None:
        """Execute ten actions per prediction and discard stale actions on reset."""
        chunks = [np.full((32, 7), value, dtype=np.float32) for value in (1, 2, 3)]
        predictor = SimpleNamespace(predict_actions=Mock(side_effect=chunks), reset=Mock(), close=Mock())
        policy = ActionChunkPolicy(Target(lambda: predictor, target_path="tests.predictor"), execution_horizon=10)
        outputs = [policy.act({"step": index}, "move") for index in range(11)]
        self.assertEqual([call.args[0]["step"] for call in predictor.predict_actions.call_args_list], [0, 10])
        np.testing.assert_array_equal(outputs[0], np.ones(7))
        np.testing.assert_array_equal(outputs[10], np.full(7, 2))
        policy.reset()
        predictor.reset.assert_called_once_with()
        np.testing.assert_array_equal(policy.act({"step": 11}, "move"), np.full(7, 3))
        policy.close()
        predictor.close.assert_called_once_with()
        self.assertEqual(len(policy.pending_actions), 0)

    def test_invalid_queue_configuration_and_short_predictions(self) -> None:
        """Validate execution settings before loading a predictor or exposing a partial chunk."""
        constructor = Mock()
        with self.assertRaisesRegex(ValueError, "positive"):
            ActionChunkPolicy(Target(constructor, target_path="tests.predictor"), execution_horizon=0)
        constructor.assert_not_called()
        with self.assertRaisesRegex(ValueError, "source paths"):
            ObservationMappedPolicy(Target(constructor, target_path="tests.policy"), {"camera": []})
        constructor.assert_not_called()
        predictor = SimpleNamespace(predict_actions=Mock(return_value=np.zeros((2, 7))))
        policy = ActionChunkPolicy(Target(lambda: predictor, target_path="tests.predictor"), execution_horizon=10)
        with self.assertRaisesRegex(ValueError, "cover"):
            policy.act({}, "move")
        self.assertEqual(len(policy.pending_actions), 0)

    def test_observation_mapping_preserves_native_fields(self) -> None:
        """Project nested fields without copying camera arrays or altering actions."""
        native = SimpleNamespace(act=Mock(return_value=np.zeros(7)), reset=Mock(), close=Mock())
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        policy = ObservationMappedPolicy(Target(lambda: native, target_path="tests.native"), {
            "camera": ["pixels", "image"], "position": ["robot_state", "eef", "pos"],
        })
        observation = {"pixels": {"image": image}, "robot_state": {"eef": {"pos": np.ones(3)}}}
        result = policy.act(observation, "move")
        self.assertIs(native.act.call_args.args[0]["camera"], image)
        self.assertIs(result, native.act.return_value)
        np.testing.assert_array_equal(native.act.call_args.args[0]["position"], np.ones(3))
        policy.reset()
        policy.close()
        native.reset.assert_called_once_with()
        native.close.assert_called_once_with()
