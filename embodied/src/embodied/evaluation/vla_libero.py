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

"""Execute local π0.5 and GR00T action chunks in the shared LIBERO rollout."""

from collections import deque

import torch

from ..models.pi05.libero import controller_action


class ActionPolicy:
    """Replan after the exported execution horizon and clear all actions at reset."""

    def __init__(self, model):
        self.model = model
        self.pi05 = model.config.get("type") == "pi05"
        self.horizon = model.config["n_action_steps"] if self.pi05 else model.horizon
        self.queue = deque()

    def reset(self):
        self.queue.clear()

    @torch.inference_mode()
    def act(self, observation, instruction):
        # Only rollout workers need the optional simulator.
        from lerobot.sim.integrations.libero import canonical_observation

        if not self.queue:
            inputs = {"task": [instruction]}
            for key, value in canonical_observation(observation).items():
                tensor = torch.from_numpy(value)
                if key.startswith("observation.images."):
                    tensor = tensor.permute(2, 0, 1).contiguous().float() / 255.
                inputs[key] = tensor.float().unsqueeze(0)
            batch = self.model.processor(inputs)
            device = next(self.model.parameters()).device
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            predicted = self.model.predict_action_chunk(batch)
            commands = self.model.processor.decode(predicted[0, :self.horizon]).float().cpu().numpy()
            self.queue.extend(commands)
        command = self.queue.popleft()
        return controller_action(command) if self.pi05 else command

    def close(self):
        self.reset()
