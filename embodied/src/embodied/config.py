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

"""Strict recipe loading. Paths can be supplied with ASSET_ROOT or CLI overrides."""

import json
import math
import os
from pathlib import Path

import yaml

from .models.registry import MODELS


REASONERS = ("cosmos3_reasoner_edge", "cosmos3_reasoner_nano")


DEFAULTS = {
    "training": {"steps": 1, "seed": 42, "micro_batch": 1, "accumulation": 1, "max_grad_norm": 1.0,
                 "save_every": 0, "export": False, "shuffle": False},
    "loader": {"num_workers": 0, "prefetch_factor": 1, "timeout": 120, "async_h2d": False},
    "distributed": {"device": "cpu", "backend": "torch", "strategy": "fsdp2"},
    "resident_encoders": [], "model_args": {}, "data": {}, "pretrained": None, "output_dir": "outputs/train",
}


def validate_residency(model, names):
    """Only frozen encoders normally offloaded by this recipe can be selected."""
    allowed = {"fastwam": {"text_encoder"}, "openwam_alpha": {"text_encoder", "vae"}}
    if (not isinstance(names, list) or any(not isinstance(k, str) or k not in allowed.get(model, ())
                                         for k in names) or len(set(names)) != len(names)):
        raise ValueError(f"Invalid resident_encoders for {model}: {names}")


def resolve_loader(options: dict, device: str) -> dict:
    """Resolve one set of reader and transfer settings for training and benchmarking."""
    if not isinstance(options, dict) or options.keys() - DEFAULTS["loader"].keys():
        raise ValueError("Invalid loader options")
    loader = {**DEFAULTS["loader"], **options}
    for key, minimum in (("num_workers", 0), ("prefetch_factor", 1), ("timeout", 1)):
        if type(loader[key]) is not int or loader[key] < minimum:
            raise ValueError(f"loader.{key} must be an integer >= {minimum}")
    if type(loader["async_h2d"]) is not bool:
        raise ValueError("loader.async_h2d must be a boolean")
    if loader["async_h2d"] and device == "cpu":
        raise ValueError("loader.async_h2d requires CUDA or NPU")
    return loader


def load_config(source: str, overrides: list[str]) -> dict:
    """Resolve a packaged recipe or a user file and reject unknown training options."""
    path = Path(source)
    if not path.is_file():
        path = Path(__file__).with_name("recipes") / f"{source}.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or not isinstance(cfg.get("model"), str):
        raise ValueError("Expected a mapping with a model name")
    model = cfg["model"]
    if model not in MODELS:
        raise ValueError(f"Unknown model {model}. Choose from {list(MODELS)}")
    unknown = cfg.keys() - DEFAULTS.keys() - {"model"}
    if unknown:
        raise ValueError(f"Unknown options: {sorted(unknown)}")
    for key, default in DEFAULTS.items():
        if isinstance(default, dict):
            value = cfg.get(key, {})
            if not isinstance(value, dict) or (default and value.keys() - default.keys()):
                raise ValueError(f"Invalid {key} options: {value}")
            cfg[key] = {**default, **value}
        else:
            cfg.setdefault(key, default)
    model_defaults = {**dict.fromkeys(REASONERS, {"lr": 1e-6, "schedule_steps": 50}), "smoke": {},
                      "groot_n17": {"embodiment_tag": "libero_sim", "processor_path": "",
                                                "chunk_size": 40, "numerics": "lerobot"},
                      "pi05": {"tokenizer_path": "", "loss_reduction": "lerobot"},
                      "fastwam": {"wan_path": "", "adam_beta2": 0.95},
                      "cosmos3_nano": {"wan_path": "", "tokenizer_path": ""},
                      "cosmos3_generator_edge": {"frames": 9, "height": 192, "width": 320, "lr": 1e-5},
                      "cosmos3_edge": {"video_weight": 1.0, "action_weight": 1.0},
                      "openwam_alpha": {"video_weight": 1.0, "action_weight": 1.0}}
    if model in ("pi05", "groot_n17"):
        model_defaults[model].update(shard_blocks=False, activation_checkpointing=False)
    if cfg["model_args"].keys() - model_defaults[model].keys() or cfg["data"].keys() - {"path"}:
        raise ValueError("Unknown model_args or data fields")
    cfg["model_args"] = {**model_defaults[model], **cfg["model_args"]}
    if model != "smoke":
        cfg["data"].setdefault("path", "")
    for override in overrides:
        field, sep, raw = override.partition("=")
        parts = field.split(".")
        target = cfg
        for key in parts[:-1]:
            target = target.get(key) if isinstance(target, dict) else None
        if not sep or not isinstance(target, dict) or parts[-1] not in target:
            raise ValueError(f"Invalid override: {override}")
        if field == "model" or isinstance(target[parts[-1]], dict):
            raise ValueError(f"Invalid override: {override}")
        target[parts[-1]] = raw if isinstance(target[parts[-1]], str) else yaml.safe_load(raw)
    if model in ("pi05", "groot_n17"):
        for field in ("shard_blocks", "activation_checkpointing"):
            if type(cfg["model_args"][field]) is not bool:
                raise ValueError(f"model_args.{field} must be boolean")
        if cfg["model_args"]["shard_blocks"] and cfg["distributed"]["strategy"] != "fsdp2":
            raise ValueError("Block sharding requires FSDP2")
    validate_residency(model, cfg["resident_encoders"])
    train = cfg["training"]
    for field in ("steps", "micro_batch", "accumulation", "save_every", "seed"):
        minimum = 0 if field in ("seed", "save_every") else 1
        if type(train[field]) is not int or train[field] < minimum:
            raise ValueError(f"training.{field} must be an integer >= {minimum}")
    if model == "cosmos3_nano":
        if (train["micro_batch"] != 1 or train["accumulation"] != 1 or train["shuffle"]
                or train["steps"] > 100000 or cfg["loader"]["async_h2d"]
                or cfg["distributed"] != dict(device="npu", backend="torch", strategy="fsdp2")):
            raise ValueError("DROID requires NPU torch FSDP2, one ordered window per rank, "
                             "synchronous transfer and at most 100000 steps")
    if model == "cosmos3_generator_edge":
        args = cfg["model_args"]
        if train["micro_batch"] != 1:
            raise ValueError("Generator requires training.micro_batch=1")
        if type(args["frames"]) is not int or args["frames"] < 5 or args["frames"] % 4 != 1:
            raise ValueError("Expected at least 5 frames of the form 4k+1")
        if any(type(args[k]) is not int or args[k] < 32 or args[k] % 32 for k in ("height", "width")):
            raise ValueError("Video height and width must be positive multiples of 32")
        if type(args["lr"]) not in (int, float) or not 0 < args["lr"] < float("inf"):
            raise ValueError("Expected positive finite model_args.lr")
    if model in REASONERS:
        if train["micro_batch"] != 1:
            raise ValueError("VideoPhy-2 requires training.micro_batch=1. Use accumulation for larger batches.")
        horizon, lr = cfg["model_args"]["schedule_steps"], cfg["model_args"]["lr"]
        if type(horizon) is not int or horizon <= 5 or horizon < train["steps"]:
            raise ValueError("model_args.schedule_steps must exceed warmup (5) and cover training.steps")
        if type(lr) not in (int, float) or not 0 < lr < float("inf"):
            raise ValueError("Expected positive finite model_args.lr")
    if model == "fastwam":
        beta2 = cfg["model_args"]["adam_beta2"]
        if type(beta2) is not float or not 0 <= beta2 < 1:
            raise ValueError("Expected a floating-point FastWAM adam_beta2 in [0, 1)")
    if model == "pi05" and cfg["model_args"]["loss_reduction"] not in ("lerobot", "openpi"):
        raise ValueError("π0.5 loss_reduction must be lerobot or openpi")
    if model == "groot_n17":
        if cfg["model_args"]["numerics"] not in ("lerobot", "isaac"):
            raise ValueError("GR00T numerics must be lerobot or isaac")
        chunk_size = cfg["model_args"]["chunk_size"]
        if type(chunk_size) is not int or not 1 <= chunk_size <= 40:
            raise ValueError("GR00T chunk_size must be an integer from 1 to 40")
    if model in ("openwam_alpha", "cosmos3_edge"):
        weights = cfg["model_args"].values()
        if not all(type(w) in (int, float) and math.isfinite(w) and w >= 0 for w in weights) or not sum(weights):
            raise ValueError("Expected nonnegative finite loss weights with a positive sum")
    cfg["loader"] = resolve_loader(cfg["loader"], cfg["distributed"]["device"])
    limit = train["max_grad_norm"]
    if type(limit) not in (int, float) or not 0 < limit < float("inf"):
        raise ValueError("Expected positive finite training.max_grad_norm")
    if any(type(train[k]) is not bool for k in ("shuffle", "export")):
        raise ValueError("Invalid clipping threshold, shuffle or export")
    dist = cfg["distributed"]
    if (dist["backend"], dist["strategy"]) not in (("torch", "fsdp2"), ("hyper", "fsdp2"), ("torch", "ddp")):
        raise ValueError("Expected torch or hyper with fsdp2, or torch with ddp")
    if dist["device"] not in ("cpu", "cuda", "npu"):
        raise ValueError("Expected cpu, cuda or npu")
    for section, key in [(cfg, "pretrained"), (cfg["data"], "path"), (cfg["model_args"], "processor_path"),
                         (cfg["model_args"], "tokenizer_path"), (cfg["model_args"], "wan_path")]:
        if section.get(key) is not None and not isinstance(section[key], str):
            raise ValueError(f"Expected a path string for {key}")
        if section.get(key):
            section[key] = os.path.expandvars(os.path.expanduser(section[key]))
    return cfg


def check_assets(cfg: dict) -> None:
    """Report missing model, processor and dataset together before backend initialization."""
    if cfg["model"] == "smoke":
        return
    required = {"pretrained": cfg["pretrained"], "data.path": cfg["data"].get("path")}
    if cfg["model"] == "groot_n17":
        required["model_args.processor_path"] = cfg["model_args"].get("processor_path")
    if cfg["model"] in ("pi05", "cosmos3_nano"):
        required["model_args.tokenizer_path"] = cfg["model_args"]["tokenizer_path"]
    if cfg["model"] in ("fastwam", "cosmos3_nano"):
        required["model_args.wan_path"] = cfg["model_args"]["wan_path"]
    missing = [f"{k}={v}" for k, v in required.items() if not v or not Path(v).is_dir()]
    for key, value in required.items():
        if not value or not Path(value).is_dir():
            continue
        root = Path(value)
        if cfg["model"] == "cosmos3_nano":
            files = {"pretrained": ["model/.metadata"], "data.path": ["success/meta/info.json"],
                     "model_args.wan_path": ["Wan2.2_VAE.pth"],
                     "model_args.tokenizer_path": ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]}[key]
        elif cfg["model"] in REASONERS:
            files = ["meta.json"] if key == "data.path" else _reasoner_files(root, cfg["model"])
        elif cfg["model"] == "cosmos3_generator_edge":
            if key == "data.path":
                files = ["metadata.jsonl"]
            else:
                files = ["model_index.json", "transformer/config.json", "scheduler/scheduler_config.json",
                         "vae/config.json", "vae/diffusion_pytorch_model.safetensors", "text_tokenizer/tokenizer.json",
                         "text_tokenizer/tokenizer_config.json", "text_tokenizer/chat_template.jinja"]
                index = root / "transformer/diffusion_pytorch_model.safetensors.index.json"
                if index.is_file():
                    weights = json.loads(index.read_text()).get("weight_map")
                    if not isinstance(weights, dict) or not weights:
                        raise ValueError("Empty Cosmos3 generator weight index")
                    files.extend(f"transformer/{name}" for name in sorted(set(weights.values())))
                else:
                    files.append("transformer/diffusion_pytorch_model.safetensors")
        elif key == "data.path":
            files = ["meta/info.json"]
            if cfg["model"] in ("openwam_alpha", "cosmos3_edge"):
                files += ["meta/conversion.json", "meta/libero_normalization_stats.npy"]
            if cfg["model"] == "pi05":
                files.append("meta/pi05_stats.json")
        elif key == "model_args.tokenizer_path":
            files = ["tokenizer.json", "tokenizer_config.json"]
        elif key == "model_args.wan_path":
            files = ["Wan2.2_VAE.pth", "models_t5_umt5-xxl-enc-bf16.pth", "google/umt5-xxl/tokenizer.json"]
        elif key == "model_args.processor_path":
            files = ["config.json", "tokenizer.json", "preprocessor_config.json", "video_preprocessor_config.json"]
        elif cfg["model"] == "pi05":
            files = ["config.json", "model.safetensors"]
        elif cfg["model"] == "cosmos3_edge":
            files = ["transformer/config.json", "transformer/diffusion_pytorch_model.safetensors.index.json",
                     "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
                     "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
                     "vae/config.json", "vae/diffusion_pytorch_model.safetensors",
                     "text_tokenizer/tokenizer.json", "text_tokenizer/tokenizer_config.json"]
        elif cfg["model"] == "fastwam":
            files = ["libero_uncond_2cam224.pt", "libero_uncond_2cam224_dataset_stats.json"]
        else:
            files = (["config.json", "embodiment_id.json"] if cfg["model"] == "groot_n17"
                     else ["config.yaml", "tokenizer"])
            if not any(root.glob("*.safetensors")):
                missing.append(str(root / "*.safetensors"))
        missing.extend(str(root / file) for file in files if not (root / file).exists())
    if missing:
        raise FileNotFoundError("Set ASSET_ROOT or override missing directories: " + ", ".join(missing))


def _reasoner_files(root: Path, model: str) -> list[str]:
    """Validate the native VLM snapshot, whose root index references shared shards."""
    edge = model == "cosmos3_reasoner_edge"
    files = ["config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json",
             "preprocessor_config.json", "video_preprocessor_config.json"]
    if edge or not (root / "chat_template.json").is_file():
        files.append("chat_template.jinja")
    config = root / "config.json"
    expected = "cosmos3_edge" if edge else "qwen3_vl"
    if config.is_file() and json.loads(config.read_text()).get("model_type") != expected:
        raise ValueError(f"Expected {expected} metadata for {model}")
    index = root / "model.safetensors.index.json"
    if index.is_file():
        mapping = json.loads(index.read_text()).get("weight_map")
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("Empty Reasoner weight index")
        exported = {"model.visual.embeddings.patch_embedding.weight", "model.projector.norm.weight",
                    "model.language_model.embeddings.weight", "lm_head.weight"} <= mapping.keys()
        if edge and "vision_encoder/model.safetensors" not in mapping.values() and not exported:
            raise ValueError("Incomplete Cosmos3-Edge Reasoner weight index")
        if not edge and not {"model.visual.patch_embed.proj.weight", "lm_head.weight"} <= mapping.keys():
            raise ValueError("Incomplete Cosmos3-Nano Reasoner weight index")
        files.extend(sorted(set(mapping.values())))
    return files
