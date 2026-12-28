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

"""Map NVIDIA LIBERO v3 action predictions to the simulator's gripper convention."""

import numpy as np


def controller_action(action: np.ndarray) -> np.ndarray:
    """The training target is a binary open flag. LIBERO closes at +1 and opens at -1."""
    command = np.array(action, dtype=np.float32, copy=True)
    if command.shape != (7,) or not np.isfinite(command).all():
        raise ValueError("Expected a finite seven-coordinate LIBERO action")
    command[-1] = np.sign(0.5 - command[-1])
    return command
