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

"""Run the packaged WorldTrainer update path with device-window timing."""

import json
import random
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist

from embodied.config import check_assets, load_config
from embodied.distributed.backend import init_backend
from embodied.models.registry import get_model
from embodied.train import provenance
from embodied.trainer import WorldTrainer

from ..capture import capture
from ..metrics import measure_rank
from ..evidence import WindowProof, supervision
from .reference import Reference


def run(plan: dict, name: str, output: Path, *, diagnostic: bool = False, trajectory: bool = False) -> dict:
    """Train a fresh model and return this rank's evidence after synchronization."""
    batch, window = plan["batch"], plan["measurement"]
    options = {"training.seed": plan["seed"], "training.steps": window["warmup"] + window["updates"],
               "training.micro_batch": batch["micro"], "training.accumulation": batch["accumulation"],
               "training.save_every": 0, "training.export": False,
               "distributed.backend": "torch" if name.endswith("_step") else name,
               "distributed.device": plan["hardware"]["device"]}
    if name in ("torch", "hyper"):
        if "resident_encoders" in plan:
            options["resident_encoders"] = plan["resident_encoders"]
        options.update({f"loader.{key}": value for key, value in plan.get("loader", {}).items()})
    if (diagnostic or trajectory) and plan["model"] == "groot_n17":
        # The explicit Spatial order already encodes the shuffle.
        options["training.shuffle"] = False
    cfg = load_config(plan["model"], [f"{key}={value}" for key, value in options.items()])
    cfg["output_dir"] = str(output)
    check_assets(cfg)
    with init_backend(cfg["distributed"]) as backend:
        if backend.size != plan["hardware"]["devices"]:
            raise ValueError("Unexpected process count")
        seed = cfg["training"]["seed"]
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        recipe = get_model(cfg["model"])(cfg, backend.device)
        if trajectory:
            from ..trajectory import spatial_order

            order = spatial_order(plan, output, recipe.dataset)
            recipe.dataset = torch.utils.data.Subset(recipe.dataset, order)
        matched = plan["implementations"][0].endswith("_step")
        if name.endswith("_step"):
            trainer = Reference(cfg, recipe, backend)
        else:
            trainer = WorldTrainer(cfg, recipe, backend)
        native = plan["implementations"][0] in ("lerobot", "openwam", "fastwam")
        if plan["model"] == "fastwam":
            for group in trainer.optimizer.param_groups:
                if any(group.get(key) != value for key, value in recipe.optimizer_options.items()):
                    raise ValueError("FastWAM optimizer differs from the training recipe")
        torch.manual_seed(seed + backend.rank)
        rows = []

        proof = WindowProof(plan)
        observed = []

        def update():
            observed.clear()
            # Match OpenWAM's single-rank per-step seed and the aligned LeRobot flow draws.
            if trajectory and plan["model"] in ("openwam_alpha", "cosmos3_edge", "pi05"):
                torch.manual_seed(seed + trainer.step)
            row = trainer.update()
            proof.boundary(trainer.step, trainer.optimizer)
            if trainer.step > window["warmup"]:
                if len(observed) != batch["accumulation"]:
                    raise ValueError("Missing online microbatch")
                proof.work.append({key: sum(item[key] for item in observed) for key in observed[0]})
            rows.append(row)
            return len(row["window_ids"])

        api = backend.api
        if diagnostic and native:
            from ..native_trace import world_trace

            record = world_trace(trainer, plan, output, trajectory=trajectory)
        elif diagnostic:
            record = capture(trainer, cfg["training"]["steps"], output)
        else:
            # LeRobot resets the CUDA peak on every update. Preserve the full measurement window.
            suppress_reset = name == "lerobot_step" and backend.kind == "cuda"
            reset_peak = api.reset_peak_memory_stats if api else lambda: None
            target, method = recipe, trainer.windows.prepare_method
            if plan["model"] in ("openwam_alpha", "cosmos3_edge"):
                target, method = recipe.model.architecture, "prepare_inputs"
            original = getattr(target, method)

            def observe(samples, *args, **kwargs):
                if method == "prepare_inputs":
                    observed.append(supervision(plan["model"], samples))
                if trajectory and plan["model"] == "groot_n17":
                    from ..native_trace import _seed

                    # Match the diagnostic seeds for the stochastic processor and the flow draws.
                    _seed(seed + trainer.step)
                    result = original(samples, *args, **kwargs)
                    _seed(seed + trainer.step)
                else:
                    result = original(samples, *args, **kwargs)
                if method != "prepare_inputs":
                    observed.append(supervision(plan["model"], result[0]))
                return result

            guard = patch.object(api, "reset_peak_memory_stats", lambda *a, **kw: None)
            proof.boundary(0, trainer.optimizer)
            with patch.object(target, method, observe), (guard if suppress_reset else nullcontext()):
                record = measure_rank(
                    plan, backend.rank, update, backend.synchronize, dist.barrier if backend.size > 1 else lambda: None,
                    reset_peak,
                    (lambda: (api.max_memory_allocated(), api.max_memory_reserved())) if api else lambda: (0, 0),
                )
            proof.finish(trainer.optimizer, record)
            if backend.rank == 0:
                with (output / "metrics.jsonl").open("x", encoding="utf-8") as stream:
                    for row in rows:
                        print(json.dumps(row, allow_nan=False), file=stream)
        train = cfg["training"]
        effective = dict(model=cfg["model"], backend=name if matched else backend.name, devices=backend.size, seed=seed,
                         strategy=cfg["distributed"]["strategy"] if backend.size > 1 else "single",
                         micro=train["micro_batch"], accumulation=train["accumulation"],
                         global_batch=train["micro_batch"] * train["accumulation"] * backend.size,
                         steps=trainer.step, rankwise_gradient_packing=backend.large_npu_group)
        effective["resident_encoders"] = cfg["resident_encoders"]
        effective["loader"] = cfg["loader"]
        if matched or native:
            effective["scope"] = "matched_update" if matched else "native_loop"
            effective["optimizer_groups"] = [
                {k: g.get(k) for k in ("lr", "betas", "eps", "weight_decay", "foreach")}
                for g in trainer.optimizer.param_groups
            ]
        (output / f"resolved-{backend.rank}.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        cfg.pop("output_dir")
        return dict(record=record, environment=dict(device=backend.device.type, torch=str(torch.__version__)),
                    assets=dict(recipe=cfg, provenance=provenance(cfg)), effective_config=effective)
