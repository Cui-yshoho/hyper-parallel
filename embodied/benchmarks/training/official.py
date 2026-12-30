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

"""Run WorldTrainer and replay its model inputs using an isolated official PyTorch implementation."""

import argparse
import inspect
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils._pytree import tree_map
import yaml

from .capture import fingerprint
from .evidence import digest
from .native_trace import _seed, world_trace
from .official_models import load_upstream, optimizer_groups
from .policy_convergence import _write
from .trajectory import _probe, spatial_order, state_digests

MODELS = {"openpi": ("pi05", "model_args.loss_reduction=openpi"),
          "isaac": ("groot", "model_args.numerics=isaac")}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _capture(root, target, steps):
    from embodied.config import check_assets, load_config
    from embodied.distributed.backend import init_backend
    from embodied.models.registry import get_model
    from embodied.trainer import WorldTrainer

    folder = root / "candidate"
    folder.mkdir()
    (root / "batches").mkdir()
    key, option = MODELS[target]
    plan = yaml.safe_load(Path(__file__).with_name("configs").joinpath("native", key + ".yaml").read_text())
    plan["hardware"]["device"] = "npu"
    plan["measurement"].update(warmup=0, updates=steps, repeats=1)
    plan["implementations"] = [target, "torch"]
    _write(root / "plan.json", plan)
    cfg = load_config(plan["model"], [option, "training.seed=42", "training.micro_batch=1",
                                      f"training.steps={steps}", "training.shuffle=false", "distributed.device=npu",
                                      "distributed.backend=torch", "training.accumulation=1"])
    cfg["output_dir"] = str(folder)
    check_assets(cfg)
    _write(folder / "resolved-0.json", cfg)
    with init_backend(cfg["distributed"]) as backend:
        if backend.size != 1:
            raise ValueError("Expected a single NPU")
        _seed(plan["seed"])
        recipe = get_model(plan["model"])(cfg, backend.device)
        order = spatial_order(plan, folder, recipe.dataset)
        recipe.dataset = torch.utils.data.Subset(recipe.dataset, order)
        trainer = WorldTrainer(cfg, recipe, backend)
        pi = target == "openpi"
        core = trainer.model.policy.model if pi else trainer.model._groot_model
        params = {id(p): n for n, p in core.named_parameters()}
        groups = [dict(names=[params[id(p)] for p in g["params"] if p.requires_grad],
                       **{k: g[k] for k in ("lr", "betas", "eps", "weight_decay")})
                  for g in trainer.optimizer.param_groups]
        _write(root / "groups.json", groups)
        original = trainer.model.flow_loss

        def save_inputs(*args, **kwargs):
            if kwargs or len(args) != (7 if pi else 1):
                raise ValueError("Unexpected model input signature")
            batch = tree_map(lambda t: t.detach().cpu() if torch.is_tensor(t) else t, args if pi else args[0])
            torch.save(batch, root / "batches" / f"{trainer.step + 1}.pt")
            return original(*args, **kwargs)

        with patch.object(trainer.model, "flow_loss", save_inputs):
            record = world_trace(trainer, plan, folder, trajectory=True)
        _write(folder / "capture.json", dict(steps=record["steps"], scope="shared_model_inputs"))


def _forward(model, batch, pi, row):
    draws = dict(noise=[], time=[])
    if pi:
        from openpi.models_pytorch import preprocessing_pytorch as prep

        images, masks, tokens, token_mask, actions, noise, time = batch
        state = row["inputs"]["model"]["observation.state"]
        if state["dtype"] != "torch.float32":
            raise ValueError("Expected FP32 normalized proprioception")
        state = torch.tensor(state["values"], device=actions.device, dtype=torch.float32).reshape(state["shape"])
        obs = SimpleNamespace(images=dict(zip(prep.IMAGE_KEYS, images, strict=True)),
                              image_masks=dict(zip(prep.IMAGE_KEYS, masks, strict=True)),
                              tokenized_prompt=tokens, tokenized_prompt_mask=token_mask, state=state,
                              token_ar_mask=None, token_loss_mask=None)
        draws = dict(noise=[digest(noise)], time=[digest(time)])
        # The captured images have already been transformed. Disable a second random augmentation.
        preprocess = prep.preprocess_observation_pytorch
        with patch.object(prep, "preprocess_observation_pytorch", lambda ob, train: preprocess(ob, train=False)):
            return model(obs, actions, noise=noise, time=time).mean(), draws

    def observe(fn, field):
        def sample(*args, **kwargs):
            tensor = fn(*args, **kwargs)
            draws[field].append(digest(tensor))
            return tensor
        return sample

    with (patch.object(torch, "randn", observe(torch.randn, "noise")),
          patch.object(model.action_head, "sample_time", observe(model.action_head.sample_time, "time")),
          torch.autocast("npu", dtype=torch.bfloat16)):
        return model(batch)["loss"], draws


def _snapshot(root, out, named, pi, name):
    prefix = "model." if pi else "_groot_model."
    state = {key: state_digests({prefix + n: p for n, p in named.items() if p.requires_grad == active})
             for key, active in (("values", True), ("frozen", False))}
    _write(out / name, state)
    other = _read(root / "candidate" / name)
    for key in state:
        if state[key] != other[key]:
            raise ValueError(f"{name} differs in {key}")
    return state


def _reference(root, pi):
    model, named = load_upstream(pi)
    checkout = Path(inspect.getfile(type(model))).parent
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
    model.to("npu:0")
    groups = optimizer_groups(model, named, pi)
    if groups != _read(root / "groups.json"):
        raise ValueError("Parameter groups or AdamW configuration differ")
    for group in groups:
        group["params"] = [named[n] for n in group.pop("names")]
    optimizer = torch.optim.AdamW(groups, foreach=False, fused=False)
    return model, named, optimizer, commit


def _compare(root):
    plan = _read(root / "plan.json")
    target, candidate = plan["implementations"]
    pi = target == "openpi"
    steps = plan["measurement"]["updates"]
    if (candidate != "torch" or target not in MODELS or plan["model"] != ("pi05" if pi else "groot_n17")
            or _read(root / "candidate/capture.json") != dict(steps=steps, scope="shared_model_inputs")
            or steps < 1):
        raise ValueError("Incomplete or incompatible official model capture")
    out = root / "reference"
    out.mkdir()
    torch.npu.set_device(0)
    _seed(plan["seed"])
    model, named, optimizer, commit = _reference(root, pi)
    params = [p for n, p in sorted(named.items()) if p.requires_grad]
    initial = _snapshot(root, out, named, pi, "initial.json")
    with (root / "candidate/trace-0.jsonl").open() as rows, (out / "trace.jsonl").open("x") as log:
        for step in range(1, steps + 1):
            row = json.loads(rows.readline())
            if row["metrics"]["step"] != step or row["parameters"] != len(params):
                raise ValueError(f"Unexpected candidate update {step}")
            batch = torch.load(root / "batches" / f"{step}.pt", weights_only=True, map_location="cpu")
            batch = tree_map(lambda t: t.to("npu:0") if torch.is_tensor(t) else t, batch)
            optimizer.zero_grad(set_to_none=True)
            _seed(plan["seed"] + step - 1)
            loss, draws = _forward(model, batch, pi, row)
            if draws != row["rng"]["draws"] or loss.item() != row["metrics"]["loss"]:
                raise ValueError(f"Step {step} draws or loss differ, {loss.item()} vs {row['metrics']['loss']}")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            before = _probe(params, step - 1)
            probes = dict(before=fingerprint(before), grad=fingerprint(_probe([p.grad for p in params], step - 1)))
            optimizer.step()
            after = _probe(params, step - 1)
            probes.update(after=fingerprint(after), delta=fingerprint(after - before))
            for key in ("exp_avg", "exp_avg_sq"):
                probes[key] = fingerprint(_probe([optimizer.state[p][key] for p in params], step - 1))
            errors = [k for k, v in probes.items() if v != row["probes"][k]]
            print(json.dumps(dict(step=step, loss=loss.item(), grad_norm_pre=norm.item(), draws=draws,
                                  probes=probes, errors=errors), allow_nan=False), file=log, flush=True)
            if errors:
                raise ValueError(f"Step {step} differs in {errors}")
            if step in (100, steps):
                state = _snapshot(root, out, named, pi, f"checkpoint-{step}.json")
                if state["values"] == initial["values"] or state["frozen"] != initial["frozen"]:
                    raise ValueError(f"Unexpected mutable or frozen state at step {step}")
        if rows.read().strip():
            raise ValueError("Extra candidate updates")
    _write(root / "accuracy.json", dict(model=plan["model"], upstream=target, commit=commit, steps=steps,
           status="sampled_match", scope="shared_model_inputs", quality_verified=False, atol=0, rtol=0,
           trainable=len(params), frozen=len(named) - len(params), full_checkpoints=sorted({min(100, steps), steps})))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("capture", "compare"))
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "capture":
        if not args.model or args.steps < 1:
            parser.error("Capture requires --model and a positive step count")
        args.output.mkdir(parents=True, exist_ok=False)
        _capture(args.output.resolve(), args.model, args.steps)
    else:
        _compare(args.output.resolve())


if __name__ == "__main__":
    main()
