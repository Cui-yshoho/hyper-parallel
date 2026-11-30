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
"""Opt-in MindSpeed-MM FSDP/AdamW integration with native training and checkpoints."""

from functools import wraps
from importlib import import_module
from types import MethodType, SimpleNamespace
from typing import Any

from hyper_parallel import DTensor, SkipDTensorDispatch
from hyper_parallel.integration.torch import fully_shard
from hyper_parallel.integration.mindspeed_mm.checkpoint import build_checkpoint_bindings, build_hf_loading_binding
from hyper_parallel.integration.mindspeed_mm.expert import build_expert_bindings


class MindSpeedMMAdapter:
    """Own reversible MindSpeed-MM bindings for the initial training path."""

    def __init__(self) -> None:
        """Start with no active framework replacements."""
        self._bindings: list[tuple[Any, str, Any, Any]] = []

    def apply(self, args: Any) -> None:
        """Enable the supported path before constructing the native Trainer.

        Args:
            args: Parsed MindSpeed-MM Arguments used by this Trainer.
        """
        if self._bindings:
            raise RuntimeError("Remove the existing MindSpeed-MM Hyper patch before applying it again.")
        parallel, training, features = args.parallel, args.training, args.features
        if parallel.fully_shard_parallel_size <= 1:
            raise NotImplementedError("The initial adapter requires FSDP sharding size greater than one.")
        if any(getattr(parallel, name) != 1 for name in (
            "tensor_parallel_size",
            "ring_attention_size", "kvallgather_parallel_size", "vocab_parallel_size",
        )):
            raise NotImplementedError("TP/Ring/KV-AllGather/vocabulary parallelism are not yet wired.")
        if parallel.ulysses_parallel_size > 1 and args.model.attn_implementation != "flash_attention_2":
            raise NotImplementedError("Ulysses requires MindSpeed-MM's CP-aware flash_attention_2 implementation.")
        if training.optimizer != "adamw" or training.lora.enable:
            raise NotImplementedError("The initial adapter supports AdamW without LoRA only.")
        if training.init_model_with_meta_device and not training.load:
            raise NotImplementedError("Random initialization after meta construction is not yet wired.")
        if training.load and training.load_format not in ("dcp", "hf"):
            raise NotImplementedError("Select an explicit HF or DCP loading format.")
        if training.load_rank0_and_broadcast:
            raise NotImplementedError("Rank-zero checkpoint broadcast is not yet wired.")
        if features.enable_activation_offload and features.activation_offload_plan.impl != "legacy":
            raise NotImplementedError("Only the native legacy activation-offload path is enabled.")
        # Resolve optional framework modules only when integration is requested.
        sharding = import_module("mindspeed_mm.fsdp.distributed.fully_shard_parallel")
        optimizer_module = import_module("mindspeed_mm.fsdp.optimizer.optimizer")
        clipping = import_module("mindspeed_mm.fsdp.optimizer.clip_grad_norm")
        trainer = import_module("mindspeed_mm.fsdp.train.trainer")
        engine = import_module("mindspeed_mm.fsdp.train.train_engine")
        native_optimizer = optimizer_module.build_optimizer
        native_clip = clipping.clip_grad_norm

        @wraps(native_optimizer)
        def build_optimizer(*factory_args: Any, **factory_kwargs: Any) -> Any:
            optimizer = native_optimizer(*factory_args, **factory_kwargs)
            native_step = optimizer.step

            # Keep the actual native AdamW and its scheduler protocol. Dispatch
            # locally only while updating already-reduced Hyper parameter shards.
            @wraps(native_step)
            def step(_optimizer: Any, *step_args: Any, **step_kwargs: Any) -> Any:
                with SkipDTensorDispatch():
                    return native_step(*step_args, **step_kwargs)

            optimizer.step = MethodType(step, optimizer)
            return optimizer

        @wraps(native_clip)
        def clip_grad_norm(model: Any, *clip_args: Any, **clip_kwargs: Any) -> Any:
            # Transient storage-sharing gradients let MM retain its norm,
            # FSDP-group reductions and scaling. Never cache live gradient views.
            parameters = []
            by_identity = {}
            for name, parameter in model.named_parameters():
                gradient = getattr(parameter, "main_grad", None)
                if gradient is None:
                    gradient = parameter.grad
                if isinstance(gradient, DTensor):
                    gradient = gradient.to_local()
                proxy = SimpleNamespace(grad=gradient)
                by_identity[id(parameter)] = proxy
                parameters.append((name, proxy))
            view = SimpleNamespace(
                parameters=lambda: (parameter for _, parameter in parameters),
                named_parameters=lambda: iter(parameters),
            )
            if hasattr(model, "_ep_param_groups"):
                view._ep_param_groups = {  # pylint: disable=protected-access
                    key: [by_identity[id(parameter)] for parameter in group]
                    for key, group in model._ep_param_groups.items()  # pylint: disable=protected-access
                }
            return native_clip(view, *clip_args, **clip_kwargs)

        replacements = [
            (sharding, "fully_shard", fully_shard),
            (optimizer_module, "build_optimizer", build_optimizer),
            (trainer, "build_optimizer", build_optimizer),
            (clipping, "clip_grad_norm", clip_grad_norm),
            (engine, "clip_grad_norm", clip_grad_norm),
        ]
        if parallel.expert_parallel_size > 1:
            replacements.extend(build_expert_bindings(optimizer_module))
        checkpoint = import_module("mindspeed_mm.fsdp.checkpoint.dcp_checkpointer")
        replacements.extend(build_checkpoint_bindings(checkpoint))
        hf_utils = import_module("mindspeed_mm.fsdp.checkpoint.hf_utils")
        replacements.append(build_hf_loading_binding(hf_utils))
        bindings = [(module, name, getattr(module, name), replacement) for module, name, replacement in replacements]
        for module, name, _original, replacement in bindings:
            setattr(module, name, replacement)
        self._bindings = bindings

    def remove(self) -> None:
        """Restore native construction bindings after all Hyper work finishes."""
        if self._bindings:
            checkpoint = import_module("mindspeed_mm.fsdp.checkpoint.dcp_checkpointer")
            future = checkpoint.DistributedCheckpointer.dcp_save_future
            if future is not None:
                future.result()
        for module, name, original, replacement in reversed(self._bindings):
            if getattr(module, name) is replacement:
                setattr(module, name, original)
        self._bindings.clear()
