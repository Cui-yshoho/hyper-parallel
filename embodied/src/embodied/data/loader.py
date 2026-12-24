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

"""Map each optimizer step to disjoint, replayable rank windows."""

import time

import torch


class Windows:
    """Recreate epoch order from seed and completed updates without replaying transforms."""

    def __init__(self, recipe, settings: dict, backend):
        self.recipe = recipe
        self.size = len(recipe.dataset)
        self.settings = settings
        self.backend = backend
        self.epoch = -1
        if not self.size:
            raise ValueError("Empty dataset")

    def index(self, position: int) -> int:
        """Return one global sample index in the configured epoch order."""
        epoch, offset = divmod(position, self.size)
        if not self.settings["shuffle"]:
            return offset
        if self.epoch != epoch:
            generator = torch.Generator().manual_seed(self.settings["seed"] + epoch)
            self.order = torch.randperm(self.size, generator=generator)
            self.epoch = epoch
        return int(self.order[offset])

    def fetch(self, step: int) -> tuple[list, list]:
        """Load all microbatches for one update to compute its true denominator."""
        micro, accumulation = self.settings["micro_batch"], self.settings["accumulation"]
        batches, ids = [], []
        self.sources = []
        self.read_seconds = 0.0
        self.prepare_seconds = 0.0
        for offset in range(accumulation):
            start = ((step * accumulation + offset) * self.backend.size + self.backend.rank) * micro
            indices = [self.index(start + i) for i in range(micro)]
            start_read = time.perf_counter()
            samples = [self.recipe.dataset[i] for i in indices]
            self.read_seconds += time.perf_counter() - start_read
            ids.extend(indices)
            for sample in samples:
                if isinstance(sample, dict) and "episode_index" in sample and "frame_index" in sample:
                    self.sources.append(dict(episode=int(sample["episode_index"]), frame=int(sample["frame_index"])))
            start_prepare = time.perf_counter()
            batches.append(self.recipe.batch(samples))
            self.prepare_seconds += time.perf_counter() - start_prepare
        return batches, ids
