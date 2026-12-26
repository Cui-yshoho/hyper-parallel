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

"""One device copy ahead, independent of the dataset and model libraries."""

from collections.abc import Mapping

import torch


def _map(value, tensor_fn):
    if torch.is_tensor(value):
        return tensor_fn(value)
    if isinstance(value, Mapping):
        return {key: _map(item, tensor_fn) for key, item in value.items()}
    if isinstance(value, list):
        return [_map(item, tensor_fn) for item in value]
    if isinstance(value, tuple):
        items = [_map(item, tensor_fn) for item in value]
        return type(value)(*items) if hasattr(value, "_fields") else tuple(items)
    return value


class CopyAhead:
    """Stage prepared CPU tensors. Existing device tensors stay on their producer stream."""

    def __init__(self, backend):
        self.api = backend.api
        self.device = backend.device
        self.stream = self.api.Stream(device=self.device)
        self.nbytes = 0

    def _stage(self, batch):
        inputs, count = batch
        pinned, copied = [], []

        def move(tensor):
            if tensor.device.type != "cpu":
                return tensor
            host = tensor if tensor.is_pinned() else tensor.pin_memory()
            pinned.append(host)
            target = host.to(self.device, non_blocking=True)
            self.nbytes += tensor.numel() * tensor.element_size()
            copied.append(target)
            return target

        with self.api.stream(self.stream):
            data = _map(inputs, move)
            ready = self.api.Event()
            ready.record(self.stream)
        return data, count, ready, pinned, copied

    def batches(self, batches):
        """Submit the first transfer before the trainer reduces its supervision counts."""
        self.nbytes = 0
        return self._consume(batches, self._stage(batches[0]))

    def _consume(self, batches, pending):
        """Wait for this batch only. The next copy can run during forward and backward."""
        compute = self.api.current_stream(self.device)
        for i in range(len(batches)):
            inputs, count, ready, pinned, copied = pending
            compute.wait_event(ready)
            for tensor in copied:
                tensor.record_stream(compute)
            pending = self._stage(batches[i + 1]) if i + 1 < len(batches) else None
            yield inputs, count
            # Keep the host sources through consumption, including asynchronous DMA.
            del pinned, inputs, copied
