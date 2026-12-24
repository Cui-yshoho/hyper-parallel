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

"""Launch an embodied training job from a packaged recipe or a local YAML file."""

import argparse
import json
import hashlib
import subprocess
from importlib import metadata
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from .checkpoint import export
from .config import check_assets, load_config
from .distributed.backend import init_backend
from .models.registry import get_model
from .trainer import WorldTrainer


def provenance(cfg: dict) -> dict:
    """Identify actual imports and the data and model descriptors used by this process."""
    packages = {}
    for name in ("torch", "torch_npu", "hyper_parallel", "lerobot", "openwam", "fastwam", "embodied"):
        module = sys.modules.get(name)
        if not module or not module.__file__:
            continue
        package = "embodied-training" if name == "embodied" else name
        try:
            version = metadata.version(package)
        except metadata.PackageNotFoundError:
            version = None
        location = Path(module.__file__).resolve()
        packages[name] = dict(version=version, path=str(location))
        if name in ("embodied", "hyper_parallel", "lerobot", "openwam", "fastwam"):
            try:
                git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=location.parent,
                                     capture_output=True, text=True, check=False, timeout=5)
                if git.returncode == 0:
                    packages[name]["commit"] = git.stdout.strip()
            except (OSError, subprocess.TimeoutExpired):
                pass
    descriptors = {}
    for root, files in [(cfg["pretrained"], ("config.json", "config.yaml", "model.safetensors.index.json",
                                             "libero_uncond_2cam224_dataset_stats.json")),
                        (cfg["data"].get("path"), ("meta/info.json", "meta/stats.json", "meta/pi05_stats.json", "meta/conversion.json",
                                                  "meta/libero_normalization_stats.npy"))]:
        if root:
            for name in files:
                path = Path(root) / name
                if path.is_file():
                    descriptors[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"packages": packages, "descriptor_sha256": descriptors}


def run(cfg: dict, resume: Path | None = None) -> None:
    """Run in a fresh directory, reporting the current failure stage."""
    output = Path(cfg["output_dir"])
    primary = int(os.getenv("RANK", "0")) == 0
    trainer = None
    summary = {"status": "failed", "stage": "assets"}
    if primary:
        output.mkdir(parents=True, exist_ok=False)
    try:
        if primary:
            resolved = dict(cfg, world_size=int(os.getenv("WORLD_SIZE", "1")), torch_version=str(torch.__version__),
                            resume=str(resume) if resume else None)
            (output / "resolved_config.yaml").write_text(yaml.safe_dump(resolved), encoding="utf-8")
            (output / "metrics.jsonl").touch()
        check_assets(cfg)
        summary["stage"] = "backend"
        with init_backend(cfg["distributed"]) as backend:
            seed = cfg["training"]["seed"]
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            summary["stage"] = "model"
            recipe = get_model(cfg["model"])(cfg, backend.device)
            trainer = WorldTrainer(cfg, recipe, backend)
            if primary:
                resolved.update(provenance(cfg))
                resolved["global_batch"] = backend.size * cfg["training"]["micro_batch"] * cfg["training"]["accumulation"]
                resolved["rankwise_gradient_packing"] = backend.large_npu_group
                resolved["execution"] = "fsdp2" if backend.size > 1 else "single"
                (output / "resolved_config.yaml").write_text(yaml.safe_dump(resolved), encoding="utf-8")
            torch.manual_seed(seed + backend.rank)
            summary["stage"] = "training"
            trainer.fit(resume)
            summary["checks"] = trainer.checks
            if cfg["training"]["export"]:
                summary["stage"] = "export"
                export(recipe, backend, trainer.model, output, trainer.step)
                summary["export"] = "export"
        summary.update(status="completed", stage="done")
    except Exception as exc:
        summary["error"] = str(exc)
        raise
    finally:
        if primary:
            summary.update(steps=trainer.step if trainer else 0, metrics="metrics.jsonl", config="resolved_config.yaml")
            (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    """Expose the same arguments to console scripts and model examples."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", help="smoke, groot_n17, pi05, openwam_alpha, fastwam or a YAML path")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--output-dir")
    parser.add_argument("--steps", type=int, help="Absolute number of optimizer updates")
    parser.add_argument("--backend", choices=("torch", "hyper"))
    parser.add_argument("--device", choices=("cpu", "npu", "cuda"))
    parser.add_argument("--save-every", type=int, help="Checkpoint interval in updates, 0 disables")
    parser.add_argument("--export", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--resume", type=Path, help="Checkpoint directory, steps is an absolute target")
    parser.add_argument("--check", action="store_true", help="Validate settings and asset paths only")
    args = parser.parse_args(argv)
    try:
        for name in ("steps", "backend", "device", "save_every", "export"):
            value = getattr(args, name)
            if value is not None:
                section = "distributed" if name in ("backend", "device") else "training"
                args.set.append(f"{section}.{name}={value}")
        cfg = load_config(args.recipe, args.set)
        if args.output_dir:
            cfg["output_dir"] = args.output_dir
        if args.check:
            check_assets(cfg)
            print(yaml.safe_dump(cfg))
        else:
            run(cfg, args.resume)
    except (ValueError, OSError, ImportError, yaml.YAMLError) as exc:
        print(f"Training error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
