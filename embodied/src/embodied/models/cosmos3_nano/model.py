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

"""WorldTrainer integration with NVIDIA's already sharded Cosmos3-Nano DROID executor."""

from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp

from ...distributed.backend import Backend


def restore(pipeline, checkpoint: Path, skip) -> None:
    """Restore the base network and retain the freshly seeded DROID action head."""
    state = {"net." + name: tensor for name, tensor in pipeline.net.state_dict().items()}
    if not state or not any("action2llm" in name for name in state):
        raise ValueError("Expected the Cosmos3-Nano action network")
    required = {name: value for name, value in state.items() if not any(key in name for key in skip)}
    if not required or len(required) == len(state):
        raise ValueError("Expected the DROID action head exclusion list")
    dcp.load(required, checkpoint_id=checkpoint / "model")
    state.update(required)
    pipeline.net.load_state_dict({name[4:]: value for name, value in state.items()}, strict=True)
    if pipeline.config.ema.enabled:
        pipeline.net_ema_worker.copy_to(src_model=pipeline.net, tgt_model=pipeline.net_ema)


class Objective(torch.nn.Module):
    """Preserve the native training loss and modality reductions."""

    def __init__(self, pipeline, executor):
        super().__init__()
        self.pipeline = pipeline
        self.executor = executor
        self.iteration = 0

    def forward(self, inputs):
        output, loss = self.executor.training_step(inputs, self.iteration)
        return loss, {f"loss_{key}": output[f"flow_matching_loss_{name}"].detach()
                      for key, name in (("video", "vision"), ("action", "action"))}


class Optimizer:
    """Expose the native per-mesh optimizer groups and retain EMA and scheduler hooks."""

    def __init__(self, model, cfg):
        self.model = model
        self.inner, self.scheduler = model.executor.init_optimizer_scheduler(cfg.optimizer, cfg.scheduler)
        self.param_groups = [group for opt in self.inner for group in opt.param_groups]

    @property
    def state(self):
        return {param: state for optimizer in self.inner for param, state in optimizer.state.items()}

    def zero_grad(self, set_to_none=True):
        self.inner.zero_grad(set_to_none=set_to_none)

    def step(self):
        self.inner.step()
        self.model.executor.on_before_zero_grad(self.inner, self.scheduler, self.model.iteration)
        self.scheduler.step()
        self.model.iteration += 1


class PackedWindows:
    """Read the next upstream rank-local sample only at its assigned sequential position."""

    def __init__(self, loader, steps):
        self.iterator = iter(loader)
        self.next_index = dist.get_rank()
        self.size = dist.get_world_size() * steps

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        if index != self.next_index or index >= self.size:
            raise IndexError("Cosmos3-Nano requires sequential, single-sample rank-local reads")
        self.next_index += dist.get_world_size()
        return next(self.iterator)


class Recipe:
    """A single packed DROID window per device and optimizer step."""

    count_name = "samples"

    def __init__(self, cfg, steps, checkpoint):
        from cosmos_framework.utils.lazy_config import instantiate

        pipeline = instantiate(cfg.model)
        executor = instantiate(cfg.executor, pipeline=pipeline)
        executor.on_train_start(torch.contiguous_format)
        restore(pipeline, checkpoint, cfg.checkpoint.keys_to_skip_loading)
        self.model = Objective(pipeline, executor)
        self.dataset = PackedWindows(instantiate(cfg.dataloader_train), steps)
        self.update = Optimizer(self.model, cfg)

    def optimizer(self, model):
        return self.update

    @staticmethod
    def batch(samples):
        from cosmos_framework.runtime import device

        sample, = samples
        return device.to(sample, device="npu"), 1


class CosmosBackend(Backend):
    """The NVIDIA pipeline owns FSDP wrapping and updates its DTensor parameters directly."""

    def __init__(self, recipe):
        super().__init__(dict(device="npu", backend="torch", strategy="cosmos"))
        self.update = recipe.update

    def parallelize(self, model):
        return model

    def clip(self, model, limit):
        from cosmos_framework.callbacks.grad_clip import (
            _clip_grads_with_global_norm, _group_params_by_mesh, _total_norm_by_mesh,
        )

        model.executor.on_before_optimizer_step(self.update.inner, self.update.scheduler, model.iteration)
        groups = _group_params_by_mesh([p for group in self.update.param_groups for p in group["params"]])
        norm, _ = _total_norm_by_mesh(groups, error_if_nonfinite=True, foreach=True)
        _clip_grads_with_global_norm(groups, limit, norm, foreach=True)
        return norm.item()
