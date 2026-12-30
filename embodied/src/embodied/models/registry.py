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

"""Only import optional model dependencies for the selected recipe."""

from importlib import import_module


MODELS = {"cosmos3_nano": "cosmos3_nano.model",
          "cosmos3_generator_edge": "cosmos3_generator_edge.model",
          "cosmos3_reasoner_nano": "cosmos3_reasoner_nano.model",
          "cosmos3_reasoner_edge": "cosmos3_reasoner_edge.model",
          "groot_n17": "groot_n17.model", "openwam_alpha": "openwam_alpha.model",
          "cosmos3_edge": "cosmos3_edge.model", "pi05": "pi05.model", "fastwam": "fastwam.model", "smoke": "smoke"}


def get_model(name: str) -> type:
    """Return a recipe class without importing other models."""
    if name not in MODELS:
        raise ValueError(f"Unknown model {name}. Choose from {list(MODELS)}")
    return import_module(f"embodied.models.{MODELS[name]}").Recipe
