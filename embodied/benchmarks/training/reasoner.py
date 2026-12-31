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

"""Controlled single-device VideoPhy-2 comparison in isolated Cosmos Framework checkouts."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time

import torch

from embodied.checkpoint import descriptor_hashes
from embodied.config import check_assets, load_config
from embodied.distributed.backend import Backend
from embodied.models.cosmos3_reasoner_edge.data import VideoDialogs
from embodied.models.registry import get_model
from embodied.trainer import WorldTrainer


NVIDIA = "245d2b934c1a0a164d55193b90f724cc99760473"
SDK_DIFF = "9c619bd36afb1cd4ae4c662ba05d8ec3a41c1b0edd98b844ab5169a55188385c"
WORLD_BASE = "b52271d822c7559a255a7874011e6a2e115735fc"


def world_source() -> dict:
    """Fingerprint the installed WorldTrainer recipe and shared training code."""
    import embodied

    root = Path(embodied.__file__).resolve().parent
    digest = hashlib.sha256()
    for name in ("models/modeling_siglip.py", "models/cosmos3_reasoner_edge/model.py",
                 "models/cosmos3_reasoner_edge/backbone.py",
                 "models/cosmos3_reasoner_edge/data.py", "models/cosmos3_reasoner_edge/processor.py", "trainer.py"):
        digest.update(name.encode())
        digest.update((root / name).read_bytes())
    return dict(path=str(root), implementation="embodied", sha256=digest.hexdigest())


def source_info(implementation: str) -> dict:
    """Check the code actually imported by this worker before assigning a result label."""
    if implementation == "world":
        return world_source()

    import cosmos_framework

    path = Path(cosmos_framework.__file__).resolve().parent.parent
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()
    diff = subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=path)
    expected = NVIDIA
    fingerprint = hashlib.sha256(diff).hexdigest()
    expected_diff = SDK_DIFF if implementation == "drivingsdk" else hashlib.sha256(b"").hexdigest()
    if commit != expected or fingerprint != expected_diff:
        raise ValueError(f"Unexpected {implementation} source at {path}: {commit}, diff {fingerprint}")
    return dict(path=str(path), commit=commit, diff_sha256=fingerprint)


def reference(root: Path, device: torch.device, horizon: int) -> tuple:
    """Run the upstream or DrivingSDK model without the WorldTrainer recipe or optimizer."""
    from cosmos_framework.configs.base.reasoner.experiment.videophy2_dataflow_roles import VideoPhy2Processor
    from cosmos_framework.data.generator.processors import build_processor
    from cosmos_framework.model.generator.reasoner.cosmos3_edge import (
        Cosmos3EdgeConfig, Cosmos3EdgeForConditionalGeneration,
    )
    from cosmos_framework.model.generator.utils.safetensors_loader import load_vlm_model
    from cosmos_framework.utils.functional.lr_scheduler import LambdaWarmUpCosineScheduler
    from transformers.modeling_utils import no_init_weights

    processor = VideoPhy2Processor(build_processor(str(root)))
    config = Cosmos3EdgeConfig.from_pretrained(root, local_files_only=True)
    config.text_config.dtype = torch.float32
    with no_init_weights():
        model = Cosmos3EdgeForConditionalGeneration._from_config(
            config, dtype=torch.float32, attn_implementation="sdpa",
        )
    load_vlm_model(model, str(root), credential_path=None, parallel_dims=None)
    model.visual.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device).train()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-6, betas=(0.9, 0.95),
                                  weight_decay=0.1, eps=1e-8, foreach=False)
    schedule = LambdaWarmUpCosineScheduler(warm_up_steps=[5], cycle_lengths=[horizon], f_start=[0.05],
                                           f_min=[0.1], f_max=[1.0])
    return model, optimizer, schedule, processor


def native_batch(processor, sample: dict) -> dict:
    """Prepare a single dialog with the upstream training processor."""
    features = processor.process(sample)
    return {k: features[k][None] if k in ("input_ids", "labels", "attention_mask") else features[k]
            for k in ("input_ids", "labels", "attention_mask", "video_grid_thw", "pixel_values_videos")}


def digest(inputs: dict) -> str:
    """Fingerprint the actual processed video, labels, mask and input IDs."""
    result = hashlib.sha256()
    for key, value in sorted(inputs.items()):
        result.update(f"{key}:{value.dtype}:{list(value.shape)}".encode())
        result.update(value.contiguous().view(torch.uint8).numpy().tobytes())
    return result.hexdigest()


def run(args: argparse.Namespace) -> None:
    """Measure video decode through optimizer update, keeping evidence collection outside timing."""
    source = source_info(args.implementation)
    horizon = max(50, args.steps)
    cfg = load_config("cosmos3_reasoner_edge", [f"pretrained={args.pretrained}", f"data.path={args.data}",
                                                "training.accumulation=1", "training.shuffle=false",
                                                f"training.steps={args.steps}", f"model_args.schedule_steps={horizon}"])
    check_assets(cfg)
    backend = Backend(cfg["distributed"])
    if backend.size != 1 or not 0 < args.warmup < args.steps:
        raise ValueError("Expected one NPU and 0 < warmup < steps")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(cfg["training"]["seed"])
    dataset = VideoDialogs(args.data)
    if len(dataset) < args.steps:
        raise ValueError("Provide a distinct video per step")
    controls = []
    if args.reference:
        controls = [json.loads(line) for line in (args.reference / "metrics.jsonl").read_text().splitlines()]
        if len(controls) != args.steps:
            raise ValueError("Incomplete NVIDIA control trajectory")
    if args.implementation == "world":
        recipe = get_model(cfg["model"])(cfg, backend.device)
        trainer = WorldTrainer(cfg, recipe, backend)
        model = recipe.model.backbone
    else:
        model, optimizer, schedule, processor = reference(args.pretrained, backend.device, horizon)
    probes = (model.model.projector.norm.weight, model.language_model.layers[0].norm.weight)
    manifest = dict(implementation=args.implementation, source=source, config=cfg, warmup=args.warmup,
                    torch_version=str(torch.__version__), device=backend.api.get_device_name(0),
                    deterministic=torch.are_deterministic_algorithms_enabled(), assets=descriptor_hashes(cfg))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    with (args.output / "metrics.jsonl").open("w", encoding="utf-8") as out:
        for step in range(args.steps):
            sample = dataset[step]
            host = recipe.host_batch([sample])[0] if args.implementation == "world" else native_batch(processor, sample)
            fingerprint = digest(host)
            before = [p.detach().clone() for p in probes]
            backend.synchronize()
            backend.api.reset_peak_memory_stats()
            start = time.perf_counter()
            if args.implementation == "world":
                row = trainer.update()
                if row["window_ids"] != [step]:
                    raise ValueError("Unexpected WorldTrainer sample schedule")
                loss, norm, lr = row["loss"], row["grad_norm"], row["lr"]
            else:
                optimizer.zero_grad(set_to_none=True)
                batch = {k: v.to(backend.device) for k, v in native_batch(processor, dataset[step]).items()}
                with torch.autocast("npu", dtype=torch.bfloat16):
                    objective = model(**batch, use_cache=False, return_dict=True).loss
                objective.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True).item()
                lr = float(1e-6 * schedule(step))
                optimizer.param_groups[0]["lr"] = lr
                optimizer.step()
                loss = objective.item()
            backend.synchronize()
            elapsed = time.perf_counter() - start
            probes_grad = torch.cat([p.grad.detach().flatten() for p in probes])
            probes_update = torch.cat([(p.detach() - init).flatten() for p, init in zip(probes, before)])
            if not all(math.isfinite(v) for v in (loss, norm, lr)) or not probes_update.any():
                raise ValueError("Nonfinite trajectory or no parameter update")
            item = dict(step=step + 1, sample=dataset.rows[step]["id"], input_sha256=fingerprint,
                        tokens=host["input_ids"].numel(), supervised=int(host["labels"][:, 1:].ne(-100).sum()),
                        loss=loss, grad_norm=norm, lr=lr, seconds=elapsed,
                        peak_mib=backend.api.max_memory_allocated() / 2**20)
            torch.save(dict(grad=probes_grad.cpu(), update=probes_update.cpu()), args.output / f"{step + 1}.pt")
            print(json.dumps(item), file=out, flush=True)
            print(json.dumps(item), flush=True)
            if controls:
                control = controls[step]
                for key in ("step", "sample", "input_sha256", "lr", "supervised", "tokens"):
                    if item[key] != control[key]:
                        raise ValueError(f"Control mismatch in {key} at step {step + 1}")
                if item["loss"] != control["loss"] or item["grad_norm"] != control["grad_norm"]:
                    print(f"Step {step + 1}: loss delta {loss - control['loss']:.8g}", flush=True)
                    if args.implementation == "world":
                        raise ValueError("WorldTrainer diverged from NVIDIA")
                if args.implementation == "world":
                    expected = torch.load(args.reference / f"{step + 1}.pt", map_location="cpu", weights_only=True)
                    for key, probe in (("grad", probes_grad), ("update", probes_update)):
                        if not torch.equal(expected[key], probe.cpu()):
                            raise ValueError(f"Step {step + 1}: WorldTrainer {key} differs from NVIDIA")


def main() -> None:
    """Run one implementation per process to avoid shared imports or device state."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("implementation", choices=["nvidia", "drivingsdk", "world"])
    parser.add_argument("--pretrained", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Completed NVIDIA run for live checks")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--warmup", type=int, default=10)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
