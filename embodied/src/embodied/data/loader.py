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

import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader


def _unchanged(value):
    """Preserve raw samples and their types until the recipe collates them."""
    return value


class _Reader:
    """Only the map-style dataset crosses the spawn boundary, never the model or trainer."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __getitem__(self, request):
        position, seed, indices = request
        # A worker can run ahead or be replaced on restart. Seed by logical batch, not PID.
        random.seed(seed)
        np.random.seed(seed % 2**32)
        torch.default_generator.manual_seed(seed)
        bulk = getattr(self.dataset, "__getitems__", None)
        samples = bulk(indices) if callable(bulk) else [self.dataset[i] for i in indices]
        if len(samples) != len(indices):
            raise ValueError(f"Incomplete dataset batch at position {position}")
        return position, indices, samples


class Windows:
    """Recreate epoch order from seed and completed updates without replaying transforms."""

    def __init__(self, recipe, settings: dict, backend, loader=None):
        self.recipe = recipe
        self.size = len(recipe.dataset)
        self.settings = settings
        self.backend = backend
        self.loader = loader or {}
        host = self.loader.get("async_h2d") and hasattr(recipe, "host_batch")
        self.prepare_method = "host_batch" if host else "batch"
        self.dataset_reader = _Reader(recipe.dataset)
        self.reader = None
        self.next_position = None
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

    def _indices(self, position):
        return [self.index(position + i) for i in range(self.settings["micro_batch"])]

    def _request(self, position):
        return position, (self.settings["seed"] + position) % 2**64, self._indices(position)

    def _requests(self, start):
        # DataLoader consumes this sampler only in the parent. Keep the original DP layout.
        micro = self.settings["micro_batch"]
        stride = self.backend.size * micro
        stop = self.settings["steps"] * self.settings["accumulation"] * stride
        for position in range(start, stop, stride):
            yield self._request(position)

    def close(self):
        """Discard speculative requests. A new iterator resumes at the next committed step."""
        self.reader = None
        self.next_position = None

    def _read(self, position):
        workers = self.loader.get("num_workers", 0)
        if not workers:
            # Run the same bulk read and transforms as a worker, isolated from model RNG.
            state = random.getstate(), np.random.get_state(legacy=False), torch.get_rng_state()
            try:
                request = self._request(position)
                _, indices, samples = self.dataset_reader[request]
                return indices, samples
            finally:
                random.setstate(state[0])
                np.random.set_state(state[1])
                torch.set_rng_state(state[2])
        if self.next_position != position:
            self.close()
            self.reader = iter(DataLoader(
                self.dataset_reader, sampler=self._requests(position), batch_size=None,
                collate_fn=_unchanged, num_workers=workers, prefetch_factor=self.loader["prefetch_factor"],
                multiprocessing_context="spawn", timeout=self.loader.get("timeout", 120),
                generator=torch.Generator().manual_seed(self.settings["seed"]),
            ))
        actual, indices, samples = next(self.reader)
        if actual != position:
            raise RuntimeError(f"Expected data position {position}, received {actual}")
        self.next_position = position + self.backend.size * self.settings["micro_batch"]
        return indices, samples

    def fetch(self, step: int) -> tuple[list, list]:
        """Load all microbatches for one update to compute its true denominator."""
        micro, accumulation = self.settings["micro_batch"], self.settings["accumulation"]
        batches, ids = [], []
        self.sources = []
        self.read_seconds = 0.0
        self.prepare_seconds = 0.0
        self.encoder_timings = {}
        prepare = getattr(self.recipe, self.prepare_method)
        for offset in range(accumulation):
            start = ((step * accumulation + offset) * self.backend.size + self.backend.rank) * micro
            start_read = time.perf_counter()
            indices, samples = self._read(start)
            self.read_seconds += time.perf_counter() - start_read
            ids.extend(indices)
            for sample in samples:
                if isinstance(sample, dict) and "episode_index" in sample and "frame_index" in sample:
                    self.sources.append(dict(episode=int(sample["episode_index"]), frame=int(sample["frame_index"])))
            start_prepare = time.perf_counter()
            batches.append(prepare(samples))
            self.prepare_seconds += time.perf_counter() - start_prepare
            for key, elapsed in getattr(self.recipe, "encoder_timings", {}).items():
                self.encoder_timings[key] = self.encoder_timings.get(key, 0.0) + elapsed
        return batches, ids
