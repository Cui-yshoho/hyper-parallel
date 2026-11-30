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
"""External model configuration loading stays independent of weight restoration."""

from tempfile import TemporaryDirectory
from unittest import TestCase

from hyper_parallel.models.embodied import load_lerobot_policy_config


class TestModelConfiguration(TestCase):
    """Validate local configuration asset boundaries."""

    def test_missing_config_fails_before_optional_import(self) -> None:
        """A missing local asset fails without importing the optional policy library."""
        with TemporaryDirectory() as directory, self.assertRaises(FileNotFoundError):
            load_lerobot_policy_config(directory)
