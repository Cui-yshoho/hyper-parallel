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

"""Launch official WAM scripts in their own environment and observe the training window."""

import json
import os
import runpy
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from ..evidence import WindowProof, supervision


def command(plan: dict, name: str, output: Path) -> tuple[Path, list[str]]:
    """Resolve a local upstream checkout and pass its own Hydra configuration."""
    root = Path(os.environ[f"{name.upper()}_ROOT"]).resolve()
    assets = Path(os.environ["ASSET_ROOT"]).resolve()
    script = root / "scripts/train.py"
    if not script.is_file():
        raise FileNotFoundError(script)
    steps = sum(plan["measurement"][k] for k in ("warmup", "updates"))
    batch, seed = plan["batch"]["micro"], plan["seed"]
    path = output / "native"
    hydra = [f"hydra.run.dir={output / 'hydra'}", "hydra.job.chdir=false"]
    if name == "openwam":
        data = assets / "data/OpenWAM-LIBERO"
        weights = assets / "hf_weights/OpenWAM-Alpha-Pretrain-Foundation-Model"
        args = ["dataloader=libero", f"dataloader.dataset_dir={data}", f"training.finetune_ckpt_path={weights}",
                f"training.max_steps={steps}", "training.num_epochs=null", f"training.batch_size={batch}",
                "training.gradient_accumulation_steps=1", "training.dataset_num_workers=0",
                "training.save_steps=0", f"training.output_path={path}", f"project.output_dir={path}",
                f"project.seed={seed}"]
        required = [data / "meta/conversion.json", weights / "config.yaml"]
        if plan["model"] == "cosmos3_edge":
            weights = assets / "hf_weights/Cosmos3-Edge"
            args[2:3] = ["model=single_system", "model/video_backbone=cosmos3_edge",
                         f"model.video_backbone.model_path={weights}"]
            required = [data / "meta/conversion.json", weights / "transformer/config.json"]
    else:
        data = assets / "data/LIBERO_LeRobot_v3/libero_spatial"
        weights = assets / "hf_weights/fastwam/libero_uncond_2cam224.pt"
        stats = weights.with_name("libero_uncond_2cam224_dataset_stats.json")
        wan = assets / "hf_weights/Wan2.2-TI2V-5B"
        args = ["task=libero_uncond_2cam224_1e-4", "data=libero_2cam_lerobot_v30",
                f"data.train.dataset_dirs=[{data}]", f"+data.train.pretrained_norm_stats={stats}",
                "data.train.use_text_embed_cache=false", "model.load_text_encoder=true",
                "model.skip_dit_load_from_pretrain=true", "model.action_dit_pretrained_path=null",
                "model.redirect_common_files=false", f"model.model_id={wan}", f"model.tokenizer_model_id={wan}",
                f"resume={weights}", f"output_dir={path}", f"seed={seed}", f"max_steps={steps}",
                f"batch_size={batch}", "gradient_accumulation_steps=1", "num_workers=0", "eval_every=0",
                "save_every=0", "wandb.enabled=false"]
        required = [data / "meta/info.json", weights, stats, wan / "Wan2.2_VAE.pth"]
    if plan["hardware"]["device"] == "npu" and name == "openwam":
        args.extend(["training.initialize_model_on_cpu=true", "training.speed_preset=null"])
    if plan.get("lr_mode", "controlled") == "controlled":
        args.append("training.lr_scheduler=null" if name == "openwam" else "lr_scheduler_type=constant")
    for file in required:
        if not file.is_file():
            raise FileNotFoundError(file)
    return root, [str(script), *args, *hydra]


class _Loader:
    def __init__(self, source, run):
        self.source, self.run = source, run

    def __getattr__(self, name):
        return getattr(self.source, name)

    def __len__(self):
        return len(self.source)

    def __iter__(self):
        iterator = iter(self.source)
        while True:
            run = self.run
            if run.steps == run.warmup and run.start is None:
                run.api.synchronize()
                run.api.reset_peak_memory_stats()
                run.start = time.perf_counter()
            try:
                batch = next(iterator)
            except StopIteration:
                return
            if run.pending:
                raise ValueError("Multiple batches per native optimizer update")
            size = len(batch) if isinstance(batch, list) else len(batch["action"])
            if size != run.batch:
                raise ValueError("Native loader returned a partial batch")
            if run.proof and run.steps >= run.warmup:
                run.proof.work.append(supervision(run.model, batch))
            run.pending = True
            yield batch


def observe(bootstrap, accelerator_cls, plan: dict, trace=None, *, spatial_output=None) -> tuple[dict, list]:
    """Wrap prepared loader and optimizer without replacing the official training loop."""
    window = plan["measurement"]
    run = SimpleNamespace(steps=0, warmup=window["warmup"], start=None, pending=False,
                          batch=plan["batch"]["micro"], record=None, losses=[], hooked=False)
    run.proof = None if trace else WindowProof(plan)
    run.model = plan["model"]
    prepare, backward = accelerator_cls.prepare, accelerator_cls.backward

    def instrument(acc, *args, **kwargs):
        if spatial_output is not None and len(args) >= 3 and isinstance(args[2], torch.utils.data.DataLoader):
            from ..trajectory import spatial_order

            args[2].batch_sampler.sampler = spatial_order(plan, spatial_output, args[2].dataset)
        prepared = prepare(acc, *args, **kwargs)
        if len(args) < 3 or run.hooked:
            return prepared
        if (acc.device.type != plan["hardware"]["device"] or acc.num_processes != 1
                or acc.gradient_accumulation_steps != 1):
            raise ValueError("Unexpected native runtime layout")
        run.api = getattr(torch, acc.device.type)
        run.hooked = True
        optimizer = prepared[1]
        if run.proof:
            run.proof.boundary(0, optimizer)
        original = optimizer.step

        def step(*pos, **kw):
            result = original(*pos, **kw)
            if not run.pending or not acc.sync_gradients or acc.optimizer_step_was_skipped:
                raise ValueError("Incomplete native update")
            if trace:
                trace.finish()
            run.pending = False
            run.steps += 1
            if run.proof:
                run.proof.boundary(run.steps, optimizer)
            if run.steps == run.warmup + window["updates"]:
                run.api.synchronize()
                run.record = dict(rank=0, elapsed_s=time.perf_counter() - run.start,
                                  global_samples=[run.batch] * window["updates"],
                                  peak_allocated_bytes=run.api.max_memory_allocated(),
                                  peak_reserved_bytes=run.api.max_memory_reserved())
                if run.proof:
                    run.proof.finish(optimizer, run.record)
            return result

        optimizer.step = step
        return (*prepared[:2], _Loader(prepared[2], run), *prepared[3:])

    def track(acc, loss, *args, **kwargs):
        if run.pending:
            run.losses.append(loss.detach())
        return backward(acc, loss, *args, **kwargs)

    with patch.multiple(accelerator_cls, prepare=instrument, backward=track):
        bootstrap()
    if run.record is None or run.steps != run.warmup + window["updates"] or len(run.losses) != run.steps:
        raise ValueError("Incomplete native window or incompatible upstream API")
    return run.record, [float(value) for value in run.losses]


def run(plan: dict, name: str, output: Path, *, diagnostic=False, trajectory=False) -> dict:
    """Run this adapter inside a disposable one-rank upstream launcher."""
    from accelerate import Accelerator

    root, argv = command(plan, name, output)
    os.environ["ASSET_ROOT"] = str(Path(os.environ["ASSET_ROOT"]).resolve())
    os.chdir(root)
    sys.path.insert(0, str(root / "src" if name == "fastwam" else root))
    os.environ.update(WANDB_MODE="disabled", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    (output / "native_argv.json").write_text(json.dumps(argv), encoding="utf-8")

    def bootstrap():
        if plan["hardware"]["device"] == "npu":
            from .wan_npu import launch

            launch(name, argv[0])
        else:
            runpy.run_path(argv[0], run_name="__main__")

    with ExitStack() as stack:
        stack.enter_context(patch.object(sys, "argv", argv))
        if name == "fastwam" and plan.get("lr_mode", "controlled") == "controlled":
            from fastwam.trainer import Wan22Trainer

            # FastWAM adds a 5% warmup even to a constant schedule.
            build = Wan22Trainer._build_scheduler

            def constant(self, scheduler_type, total_train_steps, warmup_steps=0):
                return build(self, scheduler_type, total_train_steps, warmup_steps=0)

            stack.enter_context(patch.object(Wan22Trainer, "_build_scheduler", constant))
        if diagnostic:
            from ..native_trace import upstream

            with upstream(plan, output, Accelerator, trajectory=trajectory) as trace:
                _, losses = observe(bootstrap, Accelerator, plan, trace)
                record = trace.record()
        else:
            record, losses = observe(bootstrap, Accelerator, plan, spatial_output=output if trajectory else None)
    with (output / "metrics.jsonl").open("x", encoding="utf-8") as stream:
        for index, value in enumerate(losses, 1):
            print(json.dumps(dict(step=index, loss=value), allow_nan=False), file=stream)
    batch = plan["batch"]["micro"]
    return dict(record=record, assets=dict(checkout=str(root), commit=revision, root=os.environ["ASSET_ROOT"]),
                environment=dict(device=plan["hardware"]["device"], torch=str(torch.__version__)),
                effective_config=dict(model=plan["model"], backend=name, devices=1, strategy="single",
                                      seed=plan["seed"], micro=batch, accumulation=1, global_batch=batch,
                                      steps=len(losses), scope="native_loop"))
