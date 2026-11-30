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
"""Compose embodied policy models for the shared VLM and DiT training recipes."""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable, Mapping
from dataclasses import is_dataclass
from pathlib import Path
from typing import Any, TypeVar

import torch
from safetensors.torch import load_file, load_model
from torch import distributed as dist, nn
from transformers import PretrainedConfig

from hyper_parallel.distributed._builder.fsdp_adapter import FSDP2Manager
from hyper_parallel.distributed.mesh import DistributedSetup
from hyper_parallel.models.build_options import get_device_id, get_device_type
from hyper_parallel.trainer.config.resolver import import_target
from hyper_parallel.trainer.config.target import Target


_Model = TypeVar("_Model", bound=nn.Module)


def load_lerobot_policy_config(
    checkpoint: str | Path, *, policy_type: str | None = None, config_overrides: dict[str, Any] | None = None,
) -> Any:
    """Read a local policy config or construct one for a raw upstream checkpoint.

    Args:
        checkpoint: Local configuration directory.
        policy_type: Optional registered policy type for a raw native checkpoint.
        config_overrides: Native policy configuration overrides.
    """
    directory = Path(checkpoint).expanduser().resolve()
    if not (directory / "config.json").is_file():
        raise FileNotFoundError(directory / "config.json")
    # Policy registration and config parsing are optional LeRobot dependencies.
    from lerobot.configs.policies import PreTrainedConfig  # pylint: disable=import-outside-toplevel
    from lerobot.policies.factory import make_policy_config  # pylint: disable=import-outside-toplevel

    options = {"device": "cpu", **(config_overrides or {})}
    if policy_type is not None:
        return make_policy_config(policy_type, pretrained_path=directory, **options)
    overrides = [f"--{key}={value if isinstance(value, str) else json.dumps(value)}" for key, value in options.items()]
    return PreTrainedConfig.from_pretrained(directory, local_files_only=True, cli_overrides=overrides)


def _training_config(config: Any, namespace: str) -> PretrainedConfig:
    """Serialize native model configuration for the existing Trainer checkpoint contract.

    Args:
        config: Native dataclass, Transformers config, or mapping.
        namespace: Preserved namespace in the training configuration.
    """
    if is_dataclass(config):
        # LeRobot dataclass serialization includes registered choice fields.
        import draccus  # pylint: disable=import-outside-toplevel

        config = draccus.encode(config)
    elif hasattr(config, "to_dict"):
        config = config.to_dict()
    else:
        # OmegaConf resolves native configuration interpolations before serialization.
        from omegaconf import OmegaConf  # pylint: disable=import-outside-toplevel

        if OmegaConf.is_config(config):
            config = OmegaConf.to_container(config, resolve=True)
    return PretrainedConfig(**{namespace: config})


def build_model_from_yaml(
    config_files: dict[str, str], overrides: dict[str, Any], device: torch.device, *,
    dtype: torch.dtype = torch.bfloat16, config_key: str = "model",
) -> tuple[nn.Module, dict[str, Any]]:
    """Construct a YAML-selected model and return its resolved configuration.

    Args:
        config_files: Named YAML sources used by upstream interpolation.
        overrides: Factory overrides applied before interpolation.
        device: Model construction device.
        dtype: Factory model_dtype argument.
        config_key: Subtree holding the upstream factory specification.
    """
    # YAML-backed model configurations require the optional OmegaConf dependency.
    from omegaconf import OmegaConf  # pylint: disable=import-outside-toplevel

    config = OmegaConf.create({name: OmegaConf.load(filename) for name, filename in config_files.items()})
    config[config_key] = OmegaConf.merge(config[config_key], overrides)
    settings = OmegaConf.to_container(config[config_key], resolve=True)
    arguments = dict(settings)
    target = import_target(arguments.pop("_target_"), location=config_key)
    model = target(**arguments, device=str(device), model_dtype=dtype)
    return model, arguments


def build_lerobot_policy_model(config: Any, dataset_meta: Any = None) -> nn.Module:
    """Construct a registered policy using native feature resolution and deferred policy weights.

    Args:
        config: Native policy configuration.
        dataset_meta: Optional metadata supplied by the data layer.
    """
    # The optional policy library owns its registration and feature construction semantics.
    from lerobot.policies.factory import get_policy_class, make_policy  # pylint: disable=import-outside-toplevel

    if dataset_meta is not None:
        return make_policy(config, ds_meta=dataset_meta, defer_weight_load=True)
    return get_policy_class(config.type)(config)


def select_model_value(value: Any, path: str) -> Any:
    """Select a dotted mapping, attribute, or sequence path from a factory result.

    Args:
        value: Native factory result or saved configuration.
        path: Dotted path, with numeric sequence indices, or empty for the result itself.
    """
    for part in path.split(".") if path else ():
        if isinstance(value, Mapping):
            value = value[part]
        elif isinstance(value, (tuple, list)):
            value = value[int(part)]
        else:
            value = getattr(value, part)
    return value


def initialize_model(
    model: nn.Module, config: Any, device: torch.device, dtype: torch.dtype, calls: list[dict[str, Any]],
) -> None:
    """Run explicitly configured native initialization before distributed wrapping.

    Args:
        model: Restored model to initialize.
        config: Native saved configuration selected by the model builder.
        device: Trainer construction device.
        dtype: Trainer construction dtype.
        calls: Ordered method names, kwargs, config_kwargs paths and runtime_kwargs names.
    """
    runtime = {"device": device, "dtype": dtype}
    resolved = []
    for call in calls:
        unknown = call.keys() - {"method", "kwargs", "config_kwargs", "runtime_kwargs"}
        if unknown:
            raise ValueError(f"Unknown model initialization fields: {sorted(unknown)}")
        method = getattr(model, call["method"])
        options = dict(call.get("kwargs", {}))
        options.update({name: select_model_value(config, path)
                        for name, path in call.get("config_kwargs", {}).items()})
        options.update({name: runtime[key] for name, key in call.get("runtime_kwargs", {}).items()})
        inspect.signature(method).bind(**options)
        resolved.append((method, options))
    for method, options in resolved:
        method(**options)


def restore_model_weights(
    model: nn.Module, checkpoint: str | Path, *, filename: str | None = None, components: dict[str, str] | None = None,
    state_dict_transform: str | None = None, load_method: str | None = None,
) -> None:
    """Strictly restore flat or named component weights, preserving parameter identity.

    Args:
        model: Constructed model receiving the weights.
        checkpoint: Local weight file or directory when filename is provided.
        filename: Optional weight filename relative to checkpoint.
        components: Submodule paths mapped to entries in a component checkpoint.
        state_dict_transform: Optional native state dictionary conversion method.
        load_method: Optional native loader for formats requiring upstream semantics.
    """
    path = Path(checkpoint).expanduser().resolve()
    if filename is not None:
        path = path / filename
    if not path.is_file():
        raise FileNotFoundError(path)
    if components is not None and not components:
        raise ValueError("Checkpoint components must be non-empty when supplied")
    if load_method is not None:
        if components is not None or state_dict_transform:
            raise ValueError("Native load_method cannot be combined with component or key conversion options")
        getattr(model, load_method)(str(path), strict=True)
        return
    if path.suffix == ".safetensors" and components is None and state_dict_transform is None:
        load_model(model, path, strict=True, device="cpu")
        return
    state = load_file(path) if path.suffix == ".safetensors" else torch.load(
        path, map_location="cpu", weights_only=True, mmap=True,
    )
    if state_dict_transform is not None:
        state = getattr(model, state_dict_transform)(state)
    targets = {name: model.get_submodule(name) for name in components or {}}
    if components is None:
        model.load_state_dict(state, strict=True)
        return
    for name, target in targets.items():
        target.load_state_dict(state[components[name]], strict=True)


def materialize_model(
    factory: Target, device: torch.device | str, *, dtype: str = "float32", model_path: str = "",
    config_path: str = "config", config_namespace: str = "native_model", weights: Target | None = None,
    preparation: Target | None = None, adapter: Target | None = None, adapter_model_arg: str = "policy",
    method_replacements: dict[str, str] | None = None,
    method_bindings: dict[str, dict[str, str]] | None = None,
) -> nn.Module:
    """Construct, restore, prepare and adapt a model through the shared Target contract.

    Args:
        factory: Deferred upstream construction factory.
        device: Model construction device.
        dtype: Floating point construction dtype name.
        model_path: Model path in the native factory result.
        config_path: Configuration path in the native factory result.
        config_namespace: Preserved training configuration namespace.
        weights: Deferred weight restore component receiving the constructed model.
        preparation: Deferred initialization component receiving model, config, device and dtype.
        adapter: Deferred Trainer forward adapter receiving model and serializable config.
        adapter_model_arg: Constructor argument naming the wrapped model.
        method_replacements: Method patterns mapped to existing replacement factories.
        method_bindings: Native methods used by configured replacement factories.
    """
    device = torch.device(device)
    if dtype not in ("float16", "bfloat16", "float32", "float64"):
        raise ValueError(f"Unknown floating point model dtype {dtype!r}")
    parameter_dtype = getattr(torch, dtype)
    with torch.random.fork_rng(devices=[]):
        source = factory.build(device=device, dtype=parameter_dtype)
        model = select_model_value(source, model_path)
        if not isinstance(model, nn.Module):
            raise ValueError("Model factory must produce a torch.nn.Module at model_path")
        config = select_model_value(source, config_path)
        if weights is not None:
            weights.build(model=model)
        if preparation is not None:
            preparation.build(model=model, config=config, device=device, dtype=parameter_dtype)
        if adapter is not None:
            model = adapter.build(**{adapter_model_arg: model}, config=_training_config(config, config_namespace))
            if not isinstance(model, nn.Module):
                raise ValueError("Model adapter must return a torch.nn.Module")
    if method_replacements:
        # Replacement definitions also depend on checkpoint and Trainer configuration.
        from hyper_parallel.models.replacement import (  # pylint: disable=import-outside-toplevel
            MethodReplacementSpec, apply_method_replacements,
        )

        specs = [MethodReplacementSpec(match, import_target(factory_path, location=match))
                 for match, factory_path in method_replacements.items()]
        apply_method_replacements(model, specs, context={"device": device, "method_bindings": method_bindings or {}})
    return model


def build_embodied_model(
    loader: Target[nn.Module], distributed_setup: DistributedSetup, model_init_dtype: str, *,
    required_init_dtype: str, place_model: bool = True, root_only: bool = False,
    ignore_frozen_params: bool = False, model_provider: str | None = None,
) -> nn.Module:
    """Build an embodied model on the Trainer's data-parallel mesh.

    Args:
        loader: Deferred checkpoint loader that can receive the target device.
        distributed_setup: Trainer mesh, strategy, and optimizer policy.
        model_init_dtype: Parameter dtype requested by the Trainer.
        required_init_dtype: Parameter dtype supported by the configured loader.
        place_model: Whether the shared builder places the model and enables training.
        root_only: Whether FSDP uses the root forward as its only boundary.
        ignore_frozen_params: Whether to exclude frozen parameters from FSDP.
        model_provider: Optional provider resolved separately by DiTTrainer.
    """
    del model_provider
    if model_init_dtype != required_init_dtype:
        raise ValueError(f"The native loader requires model_init_dtype={required_init_dtype}, got {model_init_dtype}")
    return build_data_parallel_model(
        lambda device: loader.build(device=device, dtype=model_init_dtype), distributed_setup,
        place_model=place_model, root_only=root_only, ignore_frozen_params=ignore_frozen_params,
    )


def build_data_parallel_model(
    load_model: Callable[[torch.device], _Model], distributed_setup: DistributedSetup | None, *,
    place_model: bool = True, root_only: bool = False, ignore_frozen_params: bool = False,
) -> _Model:
    """Load a native model and apply the Trainer's FSDP strategy in place.

    Args:
        load_model: Construct the native model, receiving its target device.
        distributed_setup: Existing Trainer mesh, strategy, and optimizer policy.
        place_model: Set to False when the native loader owns placement and training mode.
        root_only: Use the root forward boundary for parameter gather and reduction.
        ignore_frozen_params: Keep frozen parameters outside the FSDP units.
    """
    if not dist.is_initialized():
        raise ValueError("The native data-parallel builder requires an initialized process group")
    if distributed_setup is None:
        raise ValueError("The native data-parallel builder requires the Trainer's distributed setup")
    world_size = dist.get_world_size()
    mesh = distributed_setup.mesh_context
    if mesh.dp_size != world_size or mesh.dp_shard_size != world_size:
        raise ValueError("The native builder requires a pure data-parallel mesh with dp_shard_size equal to world size")

    device_type = get_device_type()
    device = torch.device(device_type) if device_type == "cpu" else torch.device(device_type, get_device_id())
    model = load_model(device)
    if place_model:
        model.to(device).train()
    if world_size > 1:
        ignored_params = None
        if ignore_frozen_params:
            ignored_params = {parameter for parameter in model.parameters() if not parameter.requires_grad}
        FSDP2Manager(
            config=distributed_setup.strategy_config,
            mesh_context=mesh,
            fp32_main_params=distributed_setup.fp32_main_params,
        ).parallelize(model, ignored_params=ignored_params, root_only=root_only)
    return model
