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

"""Compare NVIDIA's DROID executor update with WorldTrainer on one eight-NPU FSDP group."""

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from .adapters.cosmos_npu import initialize
from .capture import _sample, fingerprint
from .evidence import WindowProof
from .metrics import summarize_repeats

CONFIG = Path(__file__).with_name("configs") / "cosmos3_nano.toml"
BACKENDS = ("cosmos_step", "worldtrainer")


def _seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _check_distinct(inputs):
    """Detect accidental replication of the same packed video/action window across DP ranks."""
    signature = json.dumps([inputs["video"], inputs["action"]], sort_keys=True).encode()
    keys = [None] * dist.get_world_size()
    dist.all_gather_object(keys, hashlib.sha256(signature).hexdigest())
    if len(set(keys)) != len(keys):
        raise ValueError("Repeated video/action window across data-parallel ranks")


def _snapshot(recipe, trainer=None):
    """Probe every active parameter shard and both Adam moments without gathering the model."""
    if trainer is None:
        state = {p: entry for opt in recipe.update.inner for p, entry in opt.state.items()}
    else:
        state = {p: trainer.optimizer.state[view] for p, view in trainer.shards}
    result = {}
    for name, p in recipe.model.named_parameters():
        if not p.requires_grad:
            continue
        if trainer is not None:
            name = "pipeline.net." + name.replace("time_embedder.", "time_embedder._checkpoint_wrapped_module.")
        entry = state.get(p, {})
        values = {"weight": p, "grad": p.grad, "first": entry.get("exp_avg"), "second": entry.get("exp_avg_sq")}
        result[name] = {k: fingerprint(_sample(v)) for k, v in values.items() if v is not None}
    if not any("grad" in row and "second" in row for row in result.values()):
        raise ValueError("Missing active AdamW state")
    return result


def _reference(recipe, rank, step, *, device=None):
    """Call NVIDIA's executor and optimizer directly, independently of the WorldTrainer update."""
    from cosmos_framework.callbacks.grad_clip import (
        _clip_grads_with_global_norm, _group_params_by_mesh, _total_norm_by_mesh,
    )
    if device is None:
        from cosmos_framework.runtime import device

    optimizer, scheduler = recipe.update.inner, recipe.update.scheduler
    executor = recipe.model.executor
    optimizer.zero_grad(set_to_none=True)
    batch = recipe.dataset[step * dist.get_world_size() + rank]
    outputs, loss = executor.training_step(device.to(batch, device="npu"), step)
    loss.backward()
    executor.on_before_optimizer_step(optimizer, scheduler, step)
    groups = _group_params_by_mesh([p for opt in optimizer for group in opt.param_groups for p in group["params"]])
    norm, _ = _total_norm_by_mesh(groups, error_if_nonfinite=True, foreach=True)
    _clip_grads_with_global_norm(groups, 1.0, norm, foreach=True)
    optimizer.step()
    executor.on_before_zero_grad(optimizer, scheduler, step)
    scheduler.step()
    values = dict(loss=loss.detach(), loss_action=outputs["flow_matching_loss_action"].detach(),
                  loss_video=outputs["flow_matching_loss_vision"].detach())
    metrics = {}
    for name, value in values.items():
        number = value.float().clone()
        dist.all_reduce(number)
        metrics[name] = number.item() / dist.get_world_size()
    return dict(metrics, grad_norm=norm.item())


def _standalone(checkpoint, steps):
    """Build the normal training recipe in a process with no NVIDIA source tree."""
    from embodied.config import check_assets, load_config
    from embodied.distributed.backend import Backend
    from embodied.models.cosmos3_nano.network import frequency_signature
    from embodied.models.registry import get_model
    from embodied.trainer import WorldTrainer

    if Path(os.environ["WAN_VAE_PATH"]).name != "Wan2.2_VAE.pth":
        raise ValueError("Use the Wan2.2_VAE.pth file required by the standalone recipe")
    cfg = load_config("cosmos3_nano", [
        f"pretrained={checkpoint}", f"training.steps={steps}", "data.path=" + os.environ["DROID_ROOT"],
        f"model_args.wan_path={Path(os.environ['WAN_VAE_PATH']).parent}",
        f"model_args.tokenizer_path={Path(os.environ['COSMOS_CKPT']) / 'text_tokenizer'}",
    ])
    check_assets(cfg)
    backend = Backend(cfg["distributed"])
    dist.init_process_group("hccl")
    recipe = get_model(cfg["model"])(cfg, backend.device)
    trainer = WorldTrainer(cfg, recipe, backend)
    if "cosmos_framework" in sys.modules:
        raise RuntimeError("Unexpected NVIDIA training framework in the independent worker")
    return recipe, trainer, frequency_signature(recipe.model)


def _worker(root, name, diagnostic, warmup, updates, standalone=False):
    steps = warmup + updates
    checkpoint = Path(os.environ["BASE_CHECKPOINT_PATH"])
    if standalone:
        _seed(42)
        torch.use_deterministic_algorithms(True)
        recipe, trainer, frequencies = _standalone(checkpoint, steps)
        backend, update = trainer.backend, trainer.optimizer
    else:
        cfg = initialize(CONFIG)
        from benchmarks.training.adapters.cosmos_droid import CosmosBackend, Recipe
        from embodied.trainer import WorldTrainer

        _seed(42)
        torch.use_deterministic_algorithms(True)
        recipe = Recipe(cfg, steps, checkpoint)
        backend, update, frequencies = CosmosBackend(recipe), recipe.update, recipe.frequencies
        if name == "worldtrainer":
            settings = dict(steps=steps, micro_batch=1, accumulation=1, shuffle=False, seed=42, max_grad_norm=1.0)
            trainer = WorldTrainer(dict(training=settings, output_dir=str(root)), recipe, backend)
    if dist.get_world_size() != 8:
        raise ValueError("The DROID plan uses eight ranks")
    rank = dist.get_rank()
    if any(x != frequencies for x in backend.gather(frequencies)):
        raise ValueError("Different Nano frequency buffers across ranks")
    evidence = {"frequencies": frequencies}
    proof = WindowProof(dict(measurement=dict(warmup=warmup, updates=updates)))

    def record(index, video, action, tokens):
        if diagnostic:
            evidence["inputs"] = fingerprint(dict(video=[[video]], action=[[action]], text_token_ids=[[tokens]]))
            _check_distinct(evidence["inputs"])
        elif index >= warmup:
            if video.shape[1] != 33 or action.shape != (33, 64):
                raise ValueError("Incomplete DROID window")
            proof.work.append(dict(frames=video.shape[1], pixels=video.numel() // 3,
                                   action_steps=action.shape[0] - 1, prompt_tokens=tokens.numel()))

    if standalone:
        prepare = recipe.batch

        def observed_batch(samples):
            sample, = samples
            record(sample["step"], sample["video"], sample["action"], sample["text_token_ids"])
            return prepare(samples)

        recipe.batch = observed_batch
    else:
        iterator = recipe.dataset.iterator

        def observed():
            for index, sample in enumerate(iterator):
                ((video,),), ((action,),), ((tokens,),) = (sample[k] for k in ("video", "action", "text_token_ids"))
                record(index, video, action, tokens)
                yield sample

        recipe.dataset.iterator = observed()
    for step in range(steps):
        if step == warmup:
            if not diagnostic:
                proof.boundary(step, update)
            torch.npu.synchronize()
            torch.npu.reset_peak_memory_stats()
            dist.barrier()
            start = time.perf_counter()
        _seed(42 + step * dist.get_world_size() + rank)
        metrics = trainer.update() if name == "worldtrainer" else _reference(recipe, rank, step)
        if diagnostic:
            evidence["metrics"] = {k: metrics[k] for k in ("loss", "loss_video", "loss_action", "grad_norm")}
            evidence["probes"] = _snapshot(recipe, trainer if standalone else None)
            path = root / f"rank-{rank}-step-{step + 1}.json"
            path.write_text(json.dumps(evidence, allow_nan=False), encoding="utf-8")
            if name == "worldtrainer":
                baseline = json.loads((root.parent / BACKENDS[0] / path.name).read_text(encoding="utf-8"))
                if baseline != evidence:
                    from .accuracy import _diff
                    _diff(baseline, evidence, f"step {step + 1} rank {rank}", {"max_abs": 0.0})
                    raise ValueError("Inconsistent DROID evidence")
            if rank == 0:
                print(name, step + 1, evidence["metrics"], flush=True)
    torch.npu.synchronize()
    elapsed = time.perf_counter() - start
    result = dict(rank=rank, elapsed_s=elapsed, global_samples=[8] * updates,
                  peak_allocated_bytes=torch.npu.max_memory_allocated(),
                  peak_reserved_bytes=torch.npu.max_memory_reserved())
    result["environment"] = dict(
        torch=str(torch.__version__), device=torch.npu.get_device_name(rank),
        dcp_metadata=hashlib.sha256((checkpoint / "model/.metadata").read_bytes()).hexdigest(),
        config=hashlib.sha256(CONFIG.read_bytes()).hexdigest(), seed=42, frequencies=frequencies,
        deterministic=torch.are_deterministic_algorithms_enabled(),
    )
    if not result["environment"]["deterministic"]:
        raise RuntimeError("DROID deterministic algorithms were disabled")
    if not diagnostic:
        proof.finish(update, result)
        if not result["optimizer"]["changed"]:
            raise ValueError("No measured optimizer change")
    (root / f"rank-{rank}.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    dist.destroy_process_group()


def _launch(root, name, diagnostic, warmup, updates, standalone_python=None):
    directory = root / name
    directory.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=8",
               "-m", "benchmarks.training.cosmos3_nano", "--output", str(directory),
               "--worker", name, "--warmup", str(warmup), "--updates", str(updates)]
    if diagnostic:
        command.append("--accuracy")
    env = dict(os.environ, TORCH_COMPILE_DISABLE="1", TORCHDYNAMO_DISABLE="1", PYTHONHASHSEED="42")
    cwd = None
    if standalone_python and name == "worldtrainer":
        command[0] = str(standalone_python.absolute())
        command.append("--independent-worker")
        cwd = Path(__file__).resolve().parents[2]
        env["PYTHONPATH"] = os.pathsep.join([str(cwd), str(cwd / "src")])
        env["PYTHONNOUSERSITE"] = "1"
        for key in ("COSMOS_CKPT", "BASE_CHECKPOINT_PATH", "WAN_VAE_PATH", "DROID_ROOT"):
            env[key] = str(Path(env[key]).absolute())
    with (directory / "run.log").open("x", encoding="utf-8") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, env=env, cwd=cwd)
    return [json.loads((directory / f"rank-{i}.json").read_text(encoding="utf-8")) for i in range(8)]


def main():
    """Check sequential updates before starting independent online timing runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--updates", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--accuracy", action="store_true", help="Run only the alignment check")
    parser.add_argument("--accuracy-steps", type=int, default=2)
    parser.add_argument("--standalone-python", type=Path, help="Run WorldTrainer in an independent Python environment")
    parser.add_argument("--independent-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker", choices=BACKENDS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.output.resolve()
    if args.independent_worker and args.worker != "worldtrainer":
        parser.error("--independent-worker is for the WorldTrainer worker")
    if args.worker:
        _worker(root, args.worker, args.accuracy, args.warmup, args.updates, args.independent_worker)
        return
    if args.accuracy_steps < 2:
        parser.error("Expected at least two alignment updates")
    if min(args.warmup, args.updates, args.repeats) < 1:
        parser.error("Expected a positive warmup, measurement length and repeat count")
    for variable in ("BASE_CHECKPOINT_PATH", "COSMOS_CKPT", "DROID_ROOT", "WAN_VAE_PATH"):
        if not os.environ.get(variable) or not Path(os.environ[variable]).exists():
            parser.error(f"Missing local asset {variable}")
    if not (Path(os.environ["BASE_CHECKPOINT_PATH"]) / "model/.metadata").is_file():
        parser.error("Missing converted DCP metadata")
    root.mkdir(parents=True, exist_ok=False)
    plan = dict(model="cosmos3_nano", dataset="cosmos3_droid", stage="sft", seed=42, implementations=list(BACKENDS),
                hardware=dict(device="npu", devices=8), parallel=dict(strategy="fsdp2", data_parallel_size=8),
                batch={"global": 8, "micro": 1, "accumulation": 1},
                measurement=dict(mode="end_to_end_online", warmup=args.warmup, updates=args.updates,
                                 repeats=args.repeats))
    (root / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    environment = None
    for name in BACKENDS:
        records = _launch(root / "accuracy", name, True, 0, args.accuracy_steps, args.standalone_python)
        if environment is None:
            environment = records[0]["environment"]
        if any(row["environment"] != environment for row in records):
            raise ValueError("DROID checkpoint or runtime changed during alignment")
    scope = "independent" if args.standalone_python else "shared_executor"
    gate = dict(status="sampled_match", scope=scope, distinct_ranks=True, steps=args.accuracy_steps,
                atol=0, rtol=0, environment=environment, quality_verified=False)
    (root / "accuracy/accuracy.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
    print(f"Cosmos3-Nano DROID matched {args.accuracy_steps} updates on eight ranks", flush=True)
    if args.accuracy:
        return
    runs = {name: [] for name in BACKENDS}
    for repeat in range(args.repeats):
        for name in BACKENDS:
            records = _launch(root / "performance" / str(repeat), name, False, args.warmup, args.updates, args.standalone_python)
            if any(row["environment"] != environment for row in records):
                raise ValueError("DROID checkpoint or runtime changed after alignment")
            runs[name].append(records)
            print(name, repeat + 1, "complete", flush=True)
    work = [[row["work"] for row in repeat] for group in runs.values() for repeat in group]
    if any(window != work[0] for window in work):
        raise ValueError("DROID supervision differs across launches")
    results = {name: summarize_repeats(plan, rows) for name, rows in runs.items()}
    (root / "performance/comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
