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

"""Train LIBERO Spatial policies with episode-disjoint, fixed-noise validation and native exports."""

import argparse
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset

from embodied import checkpoint
from embodied.config import check_assets, load_config
from embodied.distributed.backend import init_backend
from embodied.models.registry import get_model
from embodied.train import provenance
from embodied.trainer import WorldTrainer

from .convergence import isolated_rng
from .curves import trend

MODELS = ("pi05", "fastwam", "openwam_alpha", "cosmos3_edge")


def cosine_rate(update, total, peak, warmup, floor):
    """Return the learning rate for a one-based optimizer update, including after recovery."""
    if not 1 <= update <= total or not 0 <= warmup < total - 1:
        raise ValueError("Invalid update or warmup for cosine schedule")
    if not math.isfinite(peak) or peak <= 0 or not 0 <= floor <= 1:
        raise ValueError("Expected a positive finite peak and a minimum ratio in [0, 1]")
    if update <= warmup:
        return peak * update / warmup
    phase = (update - max(warmup, 1)) / (total - max(warmup, 1))
    return peak * (floor + (1 - floor) * (1 + math.cos(math.pi * phase)) / 2)


def spatial_split(spans, tasks, length):
    """Hold out the last complete demonstration per Spatial instruction."""
    selected, seen = {}, set()
    cursor = 0
    for row in sorted(spans, key=lambda x: x["dataset_from_index"]):
        start, end = row["dataset_from_index"], row["dataset_to_index"]
        episode = row["episode_index"]
        if episode in seen or start != cursor or end <= start:
            raise ValueError("Expected contiguous unfiltered LeRobot episodes")
        seen.add(episode)
        cursor = end
        if row["task"] in tasks:
            selected.setdefault(row["task"], []).append((episode, start, end))
    if not selected or cursor != length or set(selected) != set(tasks):
        raise ValueError("Incomplete Spatial task set or mismatched dataset length")
    train, held = [], []
    for task, episodes in selected.items():
        if len(episodes) < 2:
            raise ValueError(f"Missing training demonstrations for {task}")
        for _, start, end in episodes[:-1]:
            train.extend(range(start, end))
        episode, start, end = episodes[-1]
        if end - start < 4:
            raise ValueError("Held-out demonstration too short")
        held.extend(dict(index=start + i * (end - start) // 4, episode=episode, task=task) for i in range(4))
    return sorted(train), sorted(held, key=lambda x: x["index"])


def _split(root, length):
    import pyarrow.parquet as pq

    spatial = Path(os.environ["ASSET_ROOT"]) / "data/LIBERO_LeRobot_v3/libero_spatial"
    tasks = set(pq.read_table(spatial / "meta/tasks.parquet").column(1).to_pylist())
    if len(tasks) != 10:
        raise ValueError("Expected ten LIBERO Spatial instructions")
    names = pq.read_table(root / "meta/tasks.parquet")
    mapping = dict(zip(names["task_index"].to_pylist(), names.column(1).to_pylist()))
    pairs = pq.read_table(root / "data", columns=["episode_index", "task_index"]).group_by(
        ["episode_index", "task_index"]).aggregate([]).to_pylist()
    by_episode = {row["episode_index"]: mapping[row["task_index"]] for row in pairs}
    if len(by_episode) != len(pairs):
        raise ValueError("Expected one task per episode")
    spans = pq.read_table(root / "meta/episodes", columns=[
        "episode_index", "dataset_from_index", "dataset_to_index"]).to_pylist()
    for row in spans:
        row["task"] = by_episode[row["episode_index"]]
    return spatial_split(spans, tasks, length)


def _write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, allow_nan=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def validate(trainer, windows, draws):
    """Reuse the same observations, diffusion times and noise without changing the training RNG."""
    b = trainer.backend
    records = []
    modes = [(module, module.training) for module in trainer.model.modules()]
    with isolated_rng(b.api):
        trainer.model.eval()
        try:
            for row, inputs, count in windows:
                for draw in range(draws):
                    seed = 100000 + row["index"] * draws + draw
                    _seed(seed)
                    loss, pieces = trainer.model(inputs)
                    values = {k: float(v) for k, v in dict(pieces, loss=loss).items()}
                    if count <= 0 or not all(math.isfinite(v) for v in values.values()):
                        raise ValueError("Invalid held-out metric")
                    records.append(dict(**row, seed=seed, count=count, values=values))
        finally:
            for module, mode in modes:
                module.training = mode
    rows = sum(b.gather(records), [])
    if not rows:
        raise ValueError("Empty validation panel")
    total = sum(item["count"] for item in rows)
    means = {k: sum(item["values"][k] * item["count"] for item in rows) / total for k in rows[0]["values"]}
    return dict(step=trainer.step, observations=rows, **means)


def warm_start_wam(recipe, root, model, held, batch):
    """Import a verified endpoint while keeping the new optimizer and the next data position."""
    from .policy_report import audit_curve

    source = audit_curve(root)
    spec = json.loads((root / "spec.json").read_text())
    if (source["model"] != model or source["global_batch"] != batch or spec["held_out"] != held
            or spec["config"]["training"]["seed"] != 42):
        raise ValueError("Warm start requires a matching model, batch, seed and validation split")
    step = source["steps"]
    path = root / f"step-{step}/export/checkpoint_step_{step}.safetensors"
    recipe.model.architecture.load_checkpoint(str(path), strict=True)
    return source


def use_master_weights(optimizer):
    """Accumulate AdamW updates in FP32 on the local shards and copy back for BF16 compute."""
    if not isinstance(optimizer, torch.optim.AdamW) or optimizer.state:
        raise ValueError("Master weights require a new AdamW optimizer")
    copies = []
    for group in optimizer.param_groups:
        for i, param in enumerate(group["params"]):
            if param.dtype == torch.bfloat16:
                master = torch.nn.Parameter(param.detach().float())
                group["params"][i] = master
                copies.append((param, master))
    if not copies:
        raise ValueError("No BF16 parameters found")

    @torch.no_grad()
    def prepare(_optimizer, _args, _kwargs):
        for param, master in copies:
            master.grad = None if param.grad is None else param.grad.float()

    @torch.no_grad()
    def commit(_optimizer, _args, _kwargs):
        for param, master in copies:
            if master.grad is not None:
                param.copy_(master)
                master.grad = None

    optimizer.register_step_pre_hook(prepare)
    optimizer.register_step_post_hook(commit)


def _legacy_offset(resume, saved):
    # Old manifests record phase length, while only the original run spec records the absolute target.
    spec = resume.parent / "spec.json"
    if not spec.is_file():
        raise ValueError("Legacy warm-start checkpoint needs its original spec.json to locate the cosine phase")
    original = json.loads(spec.read_text(encoding="utf-8"))["config"]["training"]
    if (original.get("warm_start") != saved["warm_start"]
            or original.get("cosine_schedule") != saved["cosine_schedule"]):
        raise ValueError("Mismatched legacy warm-start spec.json")
    return original["steps"] - saved["cosine_schedule"]["total"]


def schedule_offset(training: dict, resume: Path | None, prior: dict | None) -> int:
    """Recover the start of this optimizer phase without reloading the original export."""
    offset = 0
    if prior is not None:
        offset = training["warm_start_step"] = prior["steps"]
    elif resume:
        manifest = json.loads((resume / "manifest.json").read_text(encoding="utf-8"))
        saved = manifest["signature"]["settings"]
        if "warm_start" in saved:
            source = saved["warm_start"]
            if not isinstance(source, str) or not source:
                raise ValueError("Invalid warm-start source")
            training["warm_start"] = source
            if "warm_start_step" in saved:
                offset = training["warm_start_step"] = saved["warm_start_step"]
            elif "cosine_schedule" in saved:
                offset = _legacy_offset(resume, saved)
            if "warm_start_step" in saved or "cosine_schedule" in saved:
                if type(offset) is not int or not 0 < offset <= manifest["step"]:
                    raise ValueError("Invalid warm-start step")
    if "cosine_schedule" in training:
        schedule = training["cosine_schedule"]
        schedule["total"] -= offset
        cosine_rate(1, **schedule)
    return offset


def resume_history(resume, output, step, offset, held, draws, batch):
    """Copy only the committed prefix. A later run in the source directory may have continued."""
    parent = resume.parent
    spec = json.loads((parent / "spec.json").read_text(encoding="utf-8"))
    if (spec["held_out"] != held or spec["draws"] != draws or spec["global_batch"] != batch
            or spec["config"]["training"]["seed"] != 42):
        raise ValueError("Checkpoint and training history have different validation settings")
    history = json.loads((parent / "validation.json").read_text(encoding="utf-8"))
    history = [row for row in history if row["step"] <= step]
    marks = [row["step"] for row in history]
    if not marks or marks[0] != offset or marks != sorted(set(marks)):
        raise ValueError("Invalid validation prefix at resume")
    losses = []
    with (parent / "training.jsonl").open(encoding="utf-8") as src, \
            (output / "training.jsonl").open("x", encoding="utf-8") as dest:
        for expected in range(offset + 1, step + 1):
            line = src.readline()
            if not line:
                raise ValueError("Incomplete training prefix at resume")
            row = json.loads(line)
            if row["step"] != expected or not math.isfinite(row["loss"]):
                raise ValueError("Invalid training prefix at resume")
            losses.append(row["loss"])
            print(line.rstrip(), file=dest)
    return history, losses


def train(args):
    """Run each checkpoint on the same training split and evaluation panel."""
    options = [f"training.steps={args.steps}", "training.shuffle=true",
               f"training.accumulation={args.accumulation}", f"distributed.backend={args.backend}"]
    if args.resident_encoders:
        options.append(f"resident_encoders={args.resident_encoders}")
    if args.adam_beta2 is not None:
        options.append(f"model_args.adam_beta2={args.adam_beta2}")
    cfg = load_config(args.model, options)
    cfg["output_dir"] = str(args.output)
    if args.edge_action_positions:
        if args.model != "cosmos3_edge":
            raise ValueError("Action position embeddings require Cosmos3-Edge")
        cfg["training"]["edge_action_positions"] = True
    if args.fp32_master:
        if args.model not in ("cosmos3_edge", "openwam_alpha") or args.save_every or args.resume:
            raise ValueError("FP32 masters require an OpenWAM or Edge run with policy exports only")
        cfg["training"]["fp32_master"] = True
    schedule = None
    if args.warm_start:
        if args.model not in ("openwam_alpha", "cosmos3_edge"):
            raise ValueError("A warm start requires an OpenWAM or Edge export")
        cfg["training"]["warm_start"] = str(args.warm_start.resolve())
    if args.peak_lr is not None:
        if args.model == "pi05":
            raise ValueError("The optional schedule is only for WAM runs")
        schedule = dict(total=args.steps, peak=args.peak_lr, warmup=args.warmup_steps, floor=args.min_lr_ratio)
        cosine_rate(1, **schedule)
        cfg["training"]["cosine_schedule"] = schedule
    elif args.warmup_steps or args.min_lr_ratio:
        raise ValueError("Specify --peak-lr to enable cosine decay")
    check_assets(cfg)
    with init_backend(cfg["distributed"]) as b:
        if args.model != "pi05":
            torch.use_deterministic_algorithms(True)
        _seed(42)
        if not b.rank:
            args.output.mkdir(parents=True, exist_ok=False)
        b.gather(True)
        recipe = get_model(args.model)(cfg, b.device)
        source = recipe.dataset
        split = _split(Path(cfg["data"]["path"]), len(source)) if not b.rank else None
        indices, held = b.gather(split)[0]
        if len(held) % b.size:
            raise ValueError("Validation must partition evenly across ranks")
        excluded = {row["episode"] for row in held}
        recipe.dataset = Subset(source, indices)
        batch = b.size * args.accumulation * cfg["training"]["micro_batch"]
        prior = warm_start_wam(recipe, args.warm_start, args.model, held, batch) if args.warm_start else None
        if args.edge_action_positions:
            from embodied.models.cosmos3_edge.position import enable_action_positions

            enable_action_positions(recipe.model.architecture)
        trainer = WorldTrainer(cfg, recipe, b)
        if args.fp32_master:
            use_master_weights(trainer.optimizer)
        offset = schedule_offset(cfg["training"], args.resume, prior)
        if args.resume:
            trainer.step = checkpoint.restore(args.resume, cfg, b, trainer.model, trainer.optimizer)
            if offset:
                cfg["training"]["warm_start_step"] = offset
        else:
            trainer.step = offset
            _seed(42 + b.rank + trainer.step * b.size)
        boundaries = []
        if args.resume:
            previous = json.loads((args.resume.parent / "spec.json").read_text(encoding="utf-8"))
            if not offset and "warm_start" in cfg["training"]:
                # Constant-rate checkpoints predating warm_start_step start at the first validation.
                offset = json.loads((args.resume.parent / "validation.json").read_text(encoding="utf-8"))[0]["step"]
                if type(offset) is not int or not 0 < offset <= trainer.step:
                    raise ValueError("Invalid legacy warm-start boundary")
                cfg["training"]["warm_start_step"] = offset
            boundaries = [n for n in previous.get("resume_steps", []) if n < trainer.step] + [trainer.step]
        if not b.rank:
            _write(args.output / "spec.json", dict(config=cfg, provenance=provenance(cfg), global_batch=batch,
                                                  resumed_from=str(args.resume.resolve()) if args.resume else None,
                                                  resume_steps=boundaries,
                                                  held_out=held, train_windows=len(indices), draws=args.draws,
                                                  deterministic=torch.are_deterministic_algorithms_enabled()))
        windows = []
        with torch.no_grad(), isolated_rng(b.api):
            for row in held[b.rank::b.size]:
                _seed(200000 + row["index"])
                item = source[row["index"]]
                if int(item["episode_index"]) != row["episode"] or item["task"] != row["task"]:
                    raise ValueError("Validation source mismatch")
                inputs, count = recipe.batch([item])
                windows.append((row, inputs, count))
        history, losses = [], []
        start_step = trainer.step
        if args.resume and not b.rank:
            history, losses = resume_history(args.resume, args.output, start_step, offset, held, args.draws, batch)
        try:
            if args.steps <= start_step:
                raise ValueError("Training target must exceed the restored step")
            for step in range(start_step, args.steps + 1):
                if step == start_step or step % args.interval == 0 or step in args.export_steps or step == args.steps:
                    metrics = validate(trainer, windows, args.draws)
                    if prior and step == prior["steps"]:
                        for key in ("loss", "loss_video", "loss_action"):
                            if not math.isclose(metrics[key], prior["validation"][-1][key], rel_tol=1e-6, abs_tol=1e-7):
                                raise ValueError(f"Warm-start validation mismatch for {key}")
                    if history and history[-1]["step"] == step:
                        if history.pop() != metrics:
                            raise ValueError("Validation changed at the restored boundary")
                    history.append(metrics)
                    if not b.rank:
                        print("validation", step, metrics["loss"], metrics.get("loss_action"), flush=True)
                        _write(args.output / "validation.json", history)
                if step in args.export_steps or step == args.steps:
                    dest = args.output / f"step-{step}"
                    if not b.rank:
                        dest.mkdir()
                    with isolated_rng(b.api):
                        checkpoint.export(recipe, b, trainer.model, dest, step)
                if step == args.steps:
                    break
                if args.save_every and step != start_step and step % args.save_every == 0:
                    checkpoint.save(args.output / f"resume-{step}", cfg, b, trainer.model, trainer.optimizer, step)
                if schedule:
                    rate = cosine_rate(step + 1 - offset, **schedule)
                    for group in trainer.optimizer.param_groups:
                        group["lr"] = rate
                row = trainer.update()
                if schedule:
                    row["lr"] = rate
                if len(row.get("source_windows", [])) != batch or any(
                        item["episode"] in excluded for item in row["source_windows"]):
                    raise ValueError("Missing source evidence or training/validation overlap")
                if not b.rank:
                    losses.append(row["loss"])
                    with (args.output / "training.jsonl").open("a", encoding="utf-8") as stream:
                        print(json.dumps(row, allow_nan=False), file=stream)
                    if row["step"] % 25 == 0:
                        print("train", row["step"], row["loss"], row["step_time_ms"], flush=True)
            if not b.rank:
                _write(args.output / "result.json", dict(start_step=offset, steps=trainer.step,
                                                         checks=trainer.checks,
                                                         training=trend(losses) if len(losses) > 1 else None,
                                                         validation=[
                                                             {k: v for k, v in r.items() if k != "observations"}
                                                             for r in history]))
        finally:
            trainer.windows.close()


def main():
    """Run in a new directory under torchrun."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=["torch", "hyper"], default="torch")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--interval", type=int, default=100)
    parser.add_argument("--draws", type=int, default=1)
    parser.add_argument("--accumulation", type=int, default=1)
    parser.add_argument("--resident-encoders", nargs="+", choices=("text_encoder", "vae"))
    parser.add_argument("--adam-beta2", type=float, help="FastWAM only. Use 0.999 for legacy checkpoints")
    parser.add_argument("--peak-lr", type=float, help="Use cosine decay from this WAM peak instead of constant LR")
    parser.add_argument("--edge-action-positions", action="store_true",
                        help="Learn a separate position embedding for each of the 32 Edge action slots")
    parser.add_argument("--fp32-master", action="store_true", help="Use FP32 AdamW master parameters for BF16 shards")
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--min-lr-ratio", type=float, default=0.0)
    parser.add_argument("--export-steps", type=int, nargs="+", default=[])
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--warm-start", type=Path, help="Load a complete OpenWAM or Edge experiment with fresh AdamW")
    args = parser.parse_args()
    if args.steps < 2 or min(args.interval, args.draws, args.accumulation) < 1 or args.save_every < 0:
        parser.error("Invalid training or validation interval")
    if any(not 0 <= n <= args.steps for n in args.export_steps):
        parser.error("Export step outside run")
    if args.warm_start and args.resume:
        parser.error("Choose one of --warm-start and --resume")
    train(args)


if __name__ == "__main__":
    main()
