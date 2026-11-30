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
"""Policy metadata normalization belongs to the trajectory data boundary."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from hyper_parallel.data.embodied.dataset import load_lerobot_metadata


class Metadata:
    """Expose the native metadata feature property without an optional dependency."""

    def __init__(self) -> None:
        self.info = SimpleNamespace(features={
            "observation.images.image": {"dtype": "video", "shape": (256, 320, 3),
                                         "names": ["height", "width", "rgb"]},
            "observation.state": {"dtype": "float32", "shape": (8,), "names": ["state"]},
        })

    @property
    def features(self) -> dict:
        """Return reader-owned feature metadata."""
        return self.info.features


class TestPolicyMetadata(TestCase):
    """Correct image-axis labels before the native factory parses policy feature shapes."""

    def test_image_labels_are_normalized_without_mutating_source_info(self) -> None:
        """Retain source shapes and other fields while exposing the native channels label."""
        metadata = Metadata()
        original = metadata.info
        factory = SimpleNamespace(LeRobotDatasetMetadata=Mock(return_value=metadata))
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "meta").mkdir()
            (root / "meta/info.json").write_text("{}")
            with patch.dict(sys.modules, {"lerobot.datasets.dataset_metadata": factory}):
                result = load_lerobot_metadata(directory, "local/test")
        self.assertIs(result, metadata)
        self.assertEqual(original.features["observation.images.image"]["names"], ["height", "width", "rgb"])
        self.assertEqual(result.features["observation.images.image"]["names"], ["height", "width", "channels"])
        self.assertEqual(result.features["observation.images.image"]["shape"], (256, 320, 3))
        self.assertEqual(result.features["observation.state"], original.features["observation.state"])

    def test_missing_local_metadata_fails_before_reader_construction(self) -> None:
        """Fail locally before importing or constructing the optional dataset reader."""
        with TemporaryDirectory() as directory, self.assertRaisesRegex(FileNotFoundError, "meta/info.json"):
            load_lerobot_metadata(directory, "local/test")
