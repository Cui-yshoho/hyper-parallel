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

"""Run the upstream single-device WAM loops with Accelerate on Ascend."""

import runpy
from types import SimpleNamespace
from unittest.mock import patch

import torch
from accelerate import Accelerator


def _openwam(script):
    # Keep Hydra, dataset, architecture, optimizer and train() in OpenWAM.
    entry = runpy.run_path(script)["main"]
    namespace = entry.__wrapped__.__globals__

    def create(cfg):
        if cfg.training.gradient_accumulation_steps != 1:
            raise ValueError("Single-process OpenWAM expects accumulation=1")
        return Accelerator(mixed_precision="no")

    with patch.dict(namespace, _build_accelerator=create):
        entry()


class _FastAccelerator:
    """Delegate to Accelerate. This FastWAM revision reads ZeRO config unconditionally for logging."""

    def __init__(self, **kwargs):
        # BF16 is already set on the native model. Do not autocast the loss.
        kwargs["mixed_precision"] = "no"
        self.accelerator = Accelerator(**kwargs)
        self.state = SimpleNamespace(deepspeed_plugin=SimpleNamespace(deepspeed_config={}))

    def __getattr__(self, name):
        return getattr(self.accelerator, name)


def _fastwam(script):
    from fastwam import runtime, trainer
    from embodied.models.fastwam.model import rotary

    instantiate = runtime.instantiate
    schedule = trainer.Wan22Trainer._build_scheduler

    def create(config, **kwargs):
        model = instantiate(config, **kwargs)
        if "model_dtype" in kwargs:
            model._vae_encode_compiled = model.vae.model.encode
            expert = model.video_expert
            expert.get_freqs = lambda f, h, w: rotary(expert.freqs, f, h, w)
        return model

    def constant(self, scheduler_type, total_train_steps, warmup_steps=0):
        return schedule(self, scheduler_type, total_train_steps, warmup_steps=0)

    # FastWAM writes a full optimizer checkpoint even with save_every=0.
    with patch.multiple(runtime, _resolve_train_device=lambda: "npu:0", instantiate=create), \
            patch.object(trainer, "Accelerator", _FastAccelerator), \
            patch.object(trainer.Wan22Trainer, "_build_scheduler", constant), \
            patch.object(trainer.Wan22Trainer, "save_checkpoint", lambda self: dict(weights_path=None, state_path=None)):
        runpy.run_path(script, run_name="__main__")


def launch(name: str, script: str) -> None:
    """Run a single NPU without the CUDA-specific DeepSpeed launcher."""
    torch.npu.set_device(0)
    prepare = Accelerator.prepare

    def place(acc, *args, **kwargs):
        if len(args) >= 3 and isinstance(args[1], torch.optim.Optimizer):
            for group in args[1].param_groups:
                group["foreach"] = False
            loader = args[2]
            if isinstance(loader, torch.utils.data.DataLoader):
                loader.batch_sampler.sampler = torch.utils.data.SequentialSampler(loader.dataset)
            kwargs["device_placement"] = [None, None, False] + [None] * (len(args) - 3)
        return prepare(acc, *args, **kwargs)

    with patch.object(Accelerator, "prepare", place):
        if name == "openwam":
            _openwam(script)
        else:
            _fastwam(script)
