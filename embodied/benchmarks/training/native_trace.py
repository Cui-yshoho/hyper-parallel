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

"""Observe independent, single-rank training loops without transferring batches between them."""

import json
import random
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import numpy as np
import torch

from .capture import _sample, fingerprint
from .evidence import digest, frozen_snapshot, observe_draws, supervision


def _input(value, field=""):
    """Keep small continuous features for bounded tolerance checks. Masks stay exact."""
    if isinstance(value, dict):
        return {str(k): _input(v, str(k)) for k, v in value.items()}
    if (torch.is_tensor(value) and value.is_floating_point() and value.numel() <= 1024
            and "mask" not in field and "pad" not in field):
        return dict(dtype=str(value.dtype), shape=list(value.shape), values=value.detach().reshape(-1).tolist())
    return fingerprint(value)


def _seed(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def _locations(optimizer, zero):
    """Map each logical parameter to its actual Adam tensor, including single-rank ZeRO-1/2."""
    if zero is None:
        for group in optimizer.param_groups:
            for param in group["params"]:
                yield param, param, 0, group
        return
    # DeepSpeed calls the underlying optimizer once per group, temporarily hiding the others.
    indices = {id(p): i for i, p in enumerate(zero.single_partition_of_fp32_groups)}
    for group in optimizer.param_groups:
        master, = group["params"]
        index = indices[id(master)]
        flat = zero.bit16_groups_flat[index]
        for param in zero.bit16_groups[index]:
            offset = (param.data_ptr() - flat.data_ptr()) // flat.element_size()
            if offset < 0 or offset + param.numel() > min(flat.numel(), master.numel()):
                raise ValueError("Cannot map a partitioned ZeRO parameter on one device")
            yield param, master, offset, group


class Trace:
    """Capture actual source windows, model inputs and parameter updates in a fresh worker."""

    def __init__(self, plan, output, stack):
        self.plan, self.stack = plan, stack
        self.model = plan["model"]
        self.stream = stack.enter_context((output / "trace-0.jsonl").open("x", encoding="utf-8"))
        self.role = output.name
        self.steps = 0
        self.sources = []
        self.inputs = {}
        self.zero = None
        self.optimizer = None
        self.probes = None
        self.losses = {}
        self.pre_clip = {}

    def loader(self, loader):
        """Set only sampling order. Keep upstream readers, transforms and collate functions."""
        if loader.num_workers or loader.batch_size != 1:
            raise ValueError("Native diagnostics require batch size 1 and num_workers=0")
        loader.batch_sampler.sampler = torch.utils.data.SequentialSampler(loader.dataset)
        dataset = loader.dataset
        if self.model == "fastwam":
            # A failed transform can trigger another raw read within the same __getitem__.
            # Associate only the final successful read with this item, even with prefetch.
            outer = dataset
            dataset = outer.lerobot_dataset.multi_dataset
            fetch = type(outer).__getitem__

            def item(instance, index):
                if instance is not outer:
                    return fetch(instance, index)
                start = len(self.sources)
                value = fetch(instance, index)
                if len(self.sources) == start:
                    raise ValueError("FastWAM returned an item without a source window")
                self.sources[start:] = [self.sources[-1]]
                return value

            self.stack.enter_context(patch.object(type(outer), "__getitem__", item))
        if self.model in ("openwam_alpha", "cosmos3_edge"):
            original = dataset._getitem_impl

            def read(index):
                result = original(index)
                episode = int(np.searchsorted(dataset._cum_n_starts, index, side="right") - 1)
                frame = (index - int(dataset._cum_n_starts[episode])) * dataset._window_stride
                self.sources.append(dict(episode=int(dataset._eps_df.iloc[episode]["episode_index"]),
                                         frame=int(frame)))
                return result

            self.stack.enter_context(patch.object(dataset, "_getitem_impl", read))
        elif self.model == "fastwam":
            original = type(dataset).__getitem__

            def read(instance, index):
                result = original(instance, index)
                if instance is dataset:
                    self.source(result)
                return result

            self.stack.enter_context(patch.object(type(dataset), "__getitem__", read))

    def seed_preprocessing(self):
        """Align the training crop and state dropout before the independent processors run."""
        if self.model == "groot_n17":
            _seed(self.plan["seed"] + self.steps)

    def source(self, batch):
        self.sources.append(dict(episode=int(batch["episode_index"]), frame=int(batch["frame_index"])))

    def attach(self, model, optimizer, zero=None, *, objective=None):
        """Both processes observe equivalent boundaries on their own model instances."""
        if self.optimizer is not None:
            raise ValueError("Multiple training optimizers")
        self.optimizer, self.zero = optimizer, zero
        self.full_model = model
        self.previous = None
        self.work = {}
        if self.model == "fastwam":
            if hasattr(model, "network"):
                # Capture the camera input before the recipe replaces it with frozen features.
                encode_video = model.encode_video

                def record_video(video):
                    self.inputs["sample"] = _input({"video": video})
                    return encode_video(video)

                self.stack.enter_context(patch.object(model, "encode_video", record_video))
                model = model.network
            modules = torch.nn.ModuleDict({"mot": model.mot, "proprio_encoder": model.proprio_encoder})
            build = model.build_inputs

            def build_inputs(sample, *args, **kwargs):
                self.work = supervision(self.model, sample)
                fields = ("video", "proprio", "action", "action_is_pad", "image_is_pad")
                self.inputs.setdefault("sample", {}).update(_input({k: sample[k] for k in fields if k in sample}))
                result = build(sample, *args, **kwargs)
                self.inputs["encoded"] = _input(result)
                self.seed_forward()
                return result

            self.stack.enter_context(patch.object(model, "build_inputs", build_inputs))
            if objective is not None:
                model, method = objective, "forward"
            else:
                method = "training_loss"
        elif self.model in ("openwam_alpha", "cosmos3_edge"):
            modules, method = model, "compute_loss"
            prepare = model.prepare_inputs

            def prepare_inputs(batch, *args, **kwargs):
                item, = batch
                self.work = supervision(self.model, batch)
                # Observe either PIL or uint8 collation without touching the batch sent upstream.
                sample = {k: item[k] for k in ("action", "action_mask", "proprio", "proprio_mask",
                                                "video_mask", "prompt", "video")}
                if isinstance(sample["video"], list):
                    sample["video"] = np.stack([np.asarray(frame) for frame in sample["video"]])
                self.inputs["sample"] = _input(sample)
                return prepare(batch, *args, **kwargs)

            self.stack.enter_context(patch.object(model, "prepare_inputs", prepare_inputs))
            if objective is not None:
                model, method = objective, "forward"
        else:
            modules, method = model, "forward"
        self.params = {id(p): n for n, p in modules.named_parameters() if p.requires_grad}
        self.trainable = {n: p for n, p in modules.named_parameters() if p.requires_grad}
        if self.model == "pi05" and objective is not None:
            model = objective
        original = getattr(model, method)

        def forward(*args, **kwargs):
            if self.losses:
                raise ValueError("Multiple forwards per diagnostic update")
            self.start_state()
            if self.model != "fastwam":
                batch = kwargs if method == "compute_loss" else args[0]
                if method == "forward" and self.model in ("openwam_alpha", "cosmos3_edge"):
                    batch = dict(batch, lambda_video=model.video_weight, lambda_action=model.action_weight)
                elif method == "forward" and isinstance(batch, dict):
                    # Only this non-training diagnostic field is excluded.
                    batch = {k: v for k, v in batch.items() if k != "logging_id"}
                    if "action_mask" in batch or "action" in batch:
                        self.work = supervision(self.model, batch)
                self.inputs["model"] = _input(batch)
                self.seed_forward()
            with ExitStack() as sampling:
                draws = observe_draws(sampling, self.model, self.full_model)
                result = original(*args, **kwargs)
            self.rng["draws"] = draws
            if isinstance(result, dict):
                loss, parts = result["loss"], result
            else:
                loss, parts = result
            self.losses = {"loss": float(loss.detach())}
            for key in ("loss_video", "loss_action"):
                if parts and key in parts:
                    value = parts[key]
                    self.losses[key] = float(value.detach() if torch.is_tensor(value) else value)
            return result

        self.stack.enter_context(patch.object(model, method, forward))
        self.stack.enter_context(optimizer.register_step_pre_hook(self.before_step))

    def start_state(self):
        if self.previous is None:
            self.frozen = frozen_snapshot(self.full_model)
            if self.model == "fastwam":
                # A single backward per update makes the leaf gradients the pre-clipping values.
                for name in ("mot.mixtures.video.head.head.weight", "mot.mixtures.action.head.weight",
                             "proprio_encoder.weight"):
                    if name in self.trainable:
                        self.stack.enter_context(self.trainable[name].register_hook(self._gradient_hook(name)))
        self.before = {n: digest(p) for n, p in self.trainable.items()}
        if self.previous is not None and self.before != self.previous:
            raise ValueError("Trainable state changed between updates")

    def _gradient_hook(self, name):
        def record(grad):
            self.pre_clip[name] = grad.detach().clone()

        return record

    def seed_forward(self):
        seed = self.plan["seed"] + self.steps
        _seed(seed)
        kind = self.plan["hardware"]["device"]
        self.rng = {"cpu": fingerprint(torch.get_rng_state())}
        if kind != "cpu":
            self.rng[kind] = fingerprint(getattr(torch, kind).get_rng_state())

    def before_step(self, optimizer, _args, _kwargs):
        if (self.probes is not None and self.zero is None) or not self.inputs or not self.losses:
            raise ValueError("Expected one observed forward before each optimizer update")
        if self.probes is None:
            self.probes, self.positions, self.norms = {}, {}, []
        for param, master, offset, group in _locations(optimizer, self.zero):
            if master.grad is None:
                continue
            key = self.params[id(param)]
            grad = master.grad.detach().reshape(-1).narrow(0, offset, param.numel())
            if key in self.probes:
                raise ValueError("Repeated optimizer parameter")
            self.norms.append(torch.linalg.vector_norm(grad.float()).square())
            self.positions[key] = (param, master, offset)
            if digest(param) != self.before[key]:
                raise ValueError(f"Parameter changed before optimizer step: {key}")
            self.probes[key] = dict(full=dict(before=self.before[key], grad=digest(grad)),
                                    initial=_sample(param), grad=_sample(grad).tolist(),
                                    dtype=str(param.dtype), shape=list(param.shape), lr=float(group["lr"]))

    def finish(self):
        """Read moments after the update, including after ZeRO has copied master weights back."""
        if not self.probes or not self.sources:
            raise ValueError("Missing optimizer update or ambiguous source window")
        if self.zero is not None and len(self.probes) != len(self.params):
            raise ValueError("Incomplete ZeRO optimizer groups")
        if self.model in ("openwam_alpha", "fastwam", "cosmos3_edge"):
            encoded = "encoded" if self.model == "fastwam" else "model"
            if not all(self.inputs.get(k) for k in ("sample", encoded)):
                raise ValueError("Missing WAM sample or encoded inputs")
            if not all(k in self.losses for k in ("loss_video", "loss_action")):
                raise ValueError("Missing video or action loss")
        if frozen_snapshot(self.full_model) != self.frozen:
            raise ValueError("Frozen parameters changed")
        self.previous = {n: digest(p) for n, p in self.trainable.items()}
        self.norm = float(torch.stack(self.norms).sum().sqrt())
        for key, (param, master, offset) in self.positions.items():
            probe = self.probes[key]
            state = self.optimizer.state[master]
            if float(state["step"]) != self.steps + 1:
                raise ValueError(f"Missing Adam update: {key}")
            moments = {k: state[k].reshape(-1).narrow(0, offset, param.numel())
                       for k in ("exp_avg", "exp_avg_sq")}
            probe["full"].update(after=self.previous[key], moments={k: digest(v) for k, v in moments.items()})
            probe["moments"] = {k: _sample(v).tolist() for k, v in moments.items()}
            probe["final"] = _sample(param).tolist()
            probe["delta"] = (_sample(param) - probe["initial"]).tolist()
            probe["initial"] = probe["initial"].tolist()
        inactive = {n: value for n, value in self.previous.items() if n not in self.probes}
        if any(self.before[n] != value for n, value in inactive.items()):
            raise ValueError("Parameter changed outside optimizer")
        self.steps += 1
        row = dict(frozen=self.frozen, inactive=inactive, work={k: int(v) for k, v in self.work.items()},
                   role=self.role, metrics=dict(step=self.steps, grad_norm=self.norm, **self.losses),
                   sources=[self.sources.pop(0)], inputs=self.inputs, rng=self.rng, probes=self.probes)
        if self.pre_clip:
            row["pre_clip"] = {name: dict(sha256=digest(grad), norm=float(grad.float().norm()))
                               for name, grad in self.pre_clip.items()}
            self.pre_clip.clear()
        print(json.dumps(row, allow_nan=False), file=self.stream, flush=True)
        self.inputs, self.losses, self.probes = {}, {}, None

    def record(self):
        if self.steps != self.plan["measurement"]["updates"] or self.probes is not None:
            raise ValueError("Incomplete native diagnostic")
        return dict(rank=0, steps=self.steps, scope="independent_pipeline")


@contextmanager
def upstream(plan, output, accelerator, *, trajectory=False):
    """Observe the real training optimizer, underneath the Accelerate wrapper."""
    with ExitStack() as stack:
        if trajectory:
            from .trajectory import Trajectory

            trace = Trajectory(plan, output, stack)
        else:
            trace = Trace(plan, output, stack)
        if trajectory and trace.model == "fastwam":
            # Accelerate returns the global norm *before* clipping. The optimizer hook sees clipped grads.
            clip = accelerator.clip_grad_norm_

            def clip_and_record(*args, **kwargs):
                norm = clip(*args, **kwargs)
                trace.pre_clip_norm = float(norm)
                return norm

            stack.enter_context(patch.object(accelerator, "clip_grad_norm_", clip_and_record))
        prepare = accelerator.prepare

        def instrument(acc, *args, **kwargs):
            if len(args) < 3 or not isinstance(args[1], torch.optim.Optimizer):
                return prepare(acc, *args, **kwargs)
            trace.loader(args[2])
            if trace.model == "groot_n17":
                # Normalize raw actions on the host on both sides. The native processor
                # still moves its own finished batch to the accelerator.
                kwargs["device_placement"] = [None, None, False] + [None] * (len(args) - 3)
            result = prepare(acc, *args, **kwargs)
            engine = getattr(result[0], "optimizer", None)
            zero = engine if hasattr(engine, "bit16_groups") else None
            trace.attach(acc.unwrap_model(result[0]), zero.optimizer if zero is not None else args[1], zero)
            return result

        stack.enter_context(patch.object(accelerator, "prepare", instrument))
        yield trace


def world_trace(trainer, plan, output, *, trajectory=False):
    """Run the real WorldTrainer reader and update with no access to reference samples."""
    with ExitStack() as stack:
        if trajectory:
            from .trajectory import Trajectory

            trace = Trajectory(plan, output, stack)
        else:
            trace = Trace(plan, output, stack)
        model = trainer.model
        if plan["model"] == "fastwam":
            model = trainer.recipe.policy
        elif plan["model"] == "pi05":
            model = model.policy
        elif plan["model"] in ("openwam_alpha", "cosmos3_edge"):
            model = model.architecture
        trace.attach(model, trainer.optimizer, objective=trainer.model)
        for _ in range(plan["measurement"]["updates"]):
            trace.seed_preprocessing()
            row = trainer.update()
            if trajectory and trace.model == "fastwam":
                trace.pre_clip_norm = row["grad_norm"]
            trace.sources = row["source_windows"]
            if trace.work and plan["model"] in ("pi05", "groot_n17"):
                for key, count in trace.work.items():
                    if row.get(key) != int(count):
                        raise ValueError(f"Incorrect supervision count: {key}")
            trace.finish()
        return trace.record()
