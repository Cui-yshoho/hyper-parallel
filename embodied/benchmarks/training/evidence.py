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

"""Evidence for dense Adam training. Timing checks run at window boundaries only."""

import hashlib
import math


class Inconclusive(ValueError):
    """The available evidence is insufficient to establish equivalence."""


def _snapshot(optimizer):
    # Accelerate and DeepSpeed wrappers may expose a flattened base optimizer.
    seen = set()
    while id(optimizer) not in seen and hasattr(optimizer, "optimizer"):
        seen.add(id(optimizer))
        optimizer = optimizer.optimizer
    result, weights = {}, {}
    states = optimizer.state
    for group_id, group in enumerate(optimizer.param_groups):
        for p in group["params"]:
            key = (group_id, id(p))
            weights[key] = digest(p)
            state = states.get(p, {})
            if "step" in state:
                step = float(state["step"])
                if not math.isfinite(step) or not step.is_integer() or step < 0:
                    raise ValueError("Invalid Adam step")
                result[key] = int(step)
    return result, weights


class WindowProof:
    """Detect missing or repeated optimizer updates independently of trainer counters."""

    def __init__(self, plan):
        window = plan["measurement"]
        self.warmup = window["warmup"]
        self.updates = window["updates"]
        self.start = {}
        self.work = []

    def boundary(self, step, optimizer):
        if step == self.warmup:
            self.start, self.weights = _snapshot(optimizer)
            if (self.warmup and not self.start) or any(n != self.warmup for n in self.start.values()):
                raise ValueError("Incomplete Adam warmup")

    def finish(self, optimizer, record):
        end, weights = _snapshot(optimizer)
        if not end or (self.warmup and end.keys() != self.start.keys()):
            raise ValueError("Missing or changed active Adam parameters")
        if any(n - self.start.get(key, 0) != self.updates for key, n in end.items()):
            raise ValueError("Incomplete Adam update count in measured window")
        if self.weights.keys() != weights.keys():
            raise ValueError("Optimizer parameter layout changed during measurement")
        changed = sum(self.weights[k] != weights[k] for k in end)
        if any(self.weights[k] != weights[k] for k in weights.keys() - end.keys()):
            raise ValueError("Inactive parameter changed during measurement")
        record["optimizer"] = dict(changed=changed, start=self.warmup, end=self.warmup + self.updates,
                                   active=len(end), groups=len({k[0] for k in end}))
        if len(self.work) != self.updates:
            raise ValueError("Missing measured training work")
        record["work"] = [{k: int(v) for k, v in row.items()} for row in self.work]
        if any(not row or min(row.values()) < 0 for row in record["work"]):
            raise ValueError("Empty measured training work")


def supervision(model, inputs):
    """Count supervision from tensors instead of inferring it from batch size."""
    if model == "groot_n17":
        return {"valid_action_elements": inputs["action_mask"].sum()}
    if model == "pi05":
        return {"action_steps": inputs["action"].shape[0] * inputs["action"].shape[1]}
    if model in ("openwam_alpha", "cosmos3_edge"):
        return {"valid_action_elements": sum(item["action_mask"].sum() for item in inputs),
                "valid_frames": sum(item["video_mask"].sum() for item in inputs)}
    if model == "fastwam":
        return {"valid_action_steps": (~inputs["action_is_pad"].bool()).sum(),
                "valid_frames": (~inputs["image_is_pad"].bool()).sum()}
    return {"valid_action_elements": inputs["mask"].sum()}


def digest(tensor):
    """Check all elements without allocating a full-size fp32 copy on the accelerator."""
    import torch

    value = tensor.detach()
    if hasattr(value, "to_local"):
        value = value.to_local()
    flat = value.reshape(-1)
    h = hashlib.sha256()
    h.update(str((tuple(value.shape), value.dtype)).encode())
    for block in flat.split(1 << 20):
        host = block.cpu().contiguous()
        if (host.is_floating_point() or host.is_complex()) and not torch.isfinite(host).all():
            raise FloatingPointError("Nonfinite tensor in training evidence")
        h.update(host.view(torch.uint8).numpy())
    return h.hexdigest()


def training_parameters(model):
    """Match upstream names without nesting the local model inside a policy."""
    prefix = getattr(model, "weight_prefix", "")
    return {prefix + name: param for name, param in model.named_parameters()}


def frozen_parameters(model) -> dict:
    """Use the original Wan checkpoint names for frozen Diffusers VAE tensors."""
    frozen = {n: p for n, p in training_parameters(model).items() if not p.requires_grad}
    if not hasattr(model, "vae_names"):
        return frozen
    prefix = "vae." if hasattr(model, "vae") else "video_backbone.vae."
    remapped = {}
    for name, param in frozen.items():
        if name.startswith(prefix):
            name = prefix + "model." + model.vae_names[name[len(prefix):]]
        if name in remapped:
            raise ValueError(f"Duplicate frozen Wan parameter name: {name}")
        remapped[name] = param
    return remapped


def frozen_snapshot(model) -> dict:
    """Fingerprint every frozen parameter, including encoders outside the sharded model."""
    return {name: digest(param) for name, param in frozen_parameters(model).items()}


def observe_draws(stack, model, policy):
    """Observe the upstream sampling calls for one diagnostic forward, without replaying them."""
    import sys

    import torch
    from unittest.mock import patch

    draws = {"noise": [], "time": []}

    def watch(owner, name, key):
        original = getattr(owner, name, None)
        if original is None:
            return

        def sample(*args, **kwargs):
            result = original(*args, **kwargs)
            draws[key].append(digest(result))
            return result

        stack.enter_context(patch.object(owner, name, sample))

    if model == "pi05":
        core = getattr(policy, "model", policy)
        watch(core, "sample_noise", "noise")
        watch(core, "sample_time", "time")
    elif model == "groot_n17":
        head = getattr(getattr(policy, "_groot_model", policy), "action_head", None)
        if head is not None:
            owner = policy if hasattr(policy, "sample_noise") else sys.modules[type(head).__module__]
            watch(owner, "sample_noise", "noise")
            watch(head, "sample_time", "time")
    elif model == "fastwam":
        watch(torch, "randn_like", "noise")
        policy = getattr(policy, "network", policy)
        for branch in ("train_video_scheduler", "train_action_scheduler"):
            watch(getattr(policy, branch, None), "sample_training_t", "time")
    elif model in ("openwam_alpha", "cosmos3_edge"):
        watch(torch, "randn_like", "noise")
        watch(torch, "randint", "time")
        for branch in ("video_backbone", "action_backbone"):
            scheduler = getattr(getattr(policy, branch, None), "scheduler", None)
            if scheduler is not None:
                draws[branch] = digest(scheduler.timesteps)
    return draws
