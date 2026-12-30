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

"""Same-layout checkpointing for root-sharded models and AdamW."""

import hashlib
import json
import random
import warnings
from pathlib import Path

import numpy as np
import torch

from .config import DEFAULTS, REASONERS
from .distributed.backend import Backend, local


def descriptor_hashes(cfg: dict) -> dict:
    """Fingerprint small asset descriptors. Weight shards and videos are not hashed."""
    descriptors = {}
    for field, names in (("wan_path", ("google/umt5-xxl/tokenizer.json",)),
                         ("tokenizer_path", ("tokenizer.json", "tokenizer_config.json")),
                         ("processor_path", ("tokenizer.json", "preprocessor_config.json"))):
        root = cfg["model_args"].get(field)
        if root:
            for name in names:
                path = Path(root) / name
                if path.is_file():
                    descriptors[f"{field}/{name}"] = hashlib.sha256(path.read_bytes()).hexdigest()
    if cfg["model"] == "cosmos3_nano":
        frequencies = Path(cfg["pretrained"]) / "frequencies.json"
        if frequencies.is_file():
            descriptors[frequencies.name] = hashlib.sha256(frequencies.read_bytes()).hexdigest()
        for root, name in ((cfg["pretrained"], "model/.metadata"),
                           (cfg["model_args"]["tokenizer_path"], "chat_template.jinja"),
                           (cfg["data"]["path"], "success/meta/info.json")):
            descriptors[name] = hashlib.sha256((Path(root) / name).read_bytes()).hexdigest()
    if cfg["model"] in REASONERS:
        for name in ("tokenizer.json", "tokenizer_config.json", "preprocessor_config.json",
                     "video_preprocessor_config.json", "chat_template.jinja", "chat_template.json"):
            path = Path(cfg["pretrained"]) / name
            if path.is_file():
                descriptors[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        descriptors["meta.json"] = hashlib.sha256((Path(cfg["data"]["path"]) / "meta.json").read_bytes()).hexdigest()
    if cfg["model"] == "cosmos3_generator_edge":
        manifest = Path(cfg["data"]["path"]) / "metadata.jsonl"
        descriptors["metadata.jsonl"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
        for name in ("model_index.json", "text_tokenizer/chat_template.jinja", "scheduler/scheduler_config.json"):
            descriptors[name] = hashlib.sha256((Path(cfg["pretrained"]) / name).read_bytes()).hexdigest()
    if cfg["model"] in ("cosmos3_edge", "cosmos3_generator_edge") and cfg["pretrained"]:
        for name in ("transformer/config.json", "transformer/diffusion_pytorch_model.safetensors.index.json",
                     "vae/config.json", "text_tokenizer/tokenizer.json", "text_tokenizer/tokenizer_config.json"):
            path = Path(cfg["pretrained"]) / name
            if path.is_file():
                descriptors[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    for root, files in [(cfg["pretrained"], ("config.json", "config.yaml", "processor_config.json",
                                             "model.safetensors.index.json",
                                             "libero_uncond_2cam224_dataset_stats.json")),
                        (cfg["data"].get("path"), ("meta/info.json", "meta/stats.json", "meta/pi05_stats.json",
                                                  "meta/conversion.json", "meta/excluded_episodes.json",
                                                  "meta/libero_normalization_stats.npy"))]:
        if root:
            for name in files:
                path = Path(root) / name
                if path.is_file():
                    descriptors[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    if cfg["model"] in ("openwam_alpha", "cosmos3_edge"):
        # Distinguish a verified empty selection file set from pre-fix manifests.
        descriptors.setdefault("meta/excluded_episodes.json", None)
    return descriptors


def signature(cfg: dict, backend: Backend) -> dict:
    """Allow a longer target run and different output options on restart."""
    settings = {k: v for k, v in cfg["training"].items() if k not in ("steps", "save_every", "export")}
    # Legacy checkpoints predate the optional official numerical conventions.
    args = dict(cfg["model_args"])
    field = {"pi05": "loss_reduction", "groot_n17": "numerics"}.get(cfg["model"])
    if field and args.get(field) == "lerobot":
        del args[field]
    if cfg.get("resident_encoders"):
        settings["resident_encoders"] = cfg["resident_encoders"]
    loader = {**DEFAULTS["loader"], **cfg.get("loader", {})}
    return dict(model=cfg["model"], args=args, weights=cfg["pretrained"], data=cfg["data"], loader=loader,
                distributed=cfg["distributed"], size=backend.size, settings=settings,
                descriptor_sha256=descriptor_hashes(cfg))


def save(path: Path, cfg: dict, backend: Backend, model, optimizer, step: int) -> None:
    """Publish the manifest only after every rank has finished its file."""
    path.mkdir(parents=True, exist_ok=True)
    state = optimizer.state_dict()
    moments = {i: {k: local(v).cpu() if torch.is_tensor(v) else v for k, v in values.items()}
               for i, values in state["state"].items()}
    np_state = np.random.get_state()
    payload = dict(model={k: local(v).cpu() for k, v in model.state_dict().items()},
                   optimizer=dict(state=moments, param_groups=state["param_groups"]),
                   torch_rng=torch.get_rng_state(), python_rng=random.getstate(),
                   numpy_rng=(np_state[0], np_state[1].tolist(), *np_state[2:]),
                   device_rng=backend.api.get_rng_state() if backend.api else None, step=step, rank=backend.rank)
    torch.save(payload, path / f"rank-{backend.rank}.pt")
    backend.gather(step)
    if backend.rank == 0:
        temporary = path / ".manifest"
        temporary.write_text(json.dumps(dict(step=step, signature=signature(cfg, backend))), encoding="utf-8")
        temporary.rename(path / "manifest.json")


def restore(path: Path, cfg: dict, backend: Backend, model, optimizer) -> int:
    """Rebind local Adam moments to the live mesh without serializing process groups."""
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    expected = signature(cfg, backend)
    if cfg["model"] in ("openwam_alpha", "cosmos3_edge") and "descriptor_sha256" not in manifest["signature"]:
        raise ValueError("Cannot verify the OpenWAM episode selection in a legacy checkpoint")
    if "descriptor_sha256" not in manifest["signature"]:
        # Legacy manifests only recorded paths. Make this weaker guarantee visible.
        warnings.warn("Legacy checkpoint has no descriptor hashes. Only paths can be checked.", stacklevel=2)
        expected.pop("descriptor_sha256")
    saved = manifest["signature"]
    if "loader" not in saved:
        if expected.pop("loader") != DEFAULTS["loader"]:
            raise ValueError("Legacy checkpoint has no loader settings. Resume with the default loader")
        warnings.warn("Legacy checkpoint has no loader settings. Assuming synchronous reads.", stacklevel=2)
    elif saved["loader"]["num_workers"] > 0 and expected["loader"]["num_workers"] > 0:
        # Worker count may change within the same reader mode. Requests use logical seeds.
        expected["loader"]["num_workers"] = saved["loader"]["num_workers"]
    if cfg["model"] == "fastwam" and "adam_beta2" not in saved["args"]:
        # Legacy optimizer state is checked below, before any live tensors are changed.
        expected["args"].pop("adam_beta2", None)
    if saved != expected:
        raise ValueError("Resume requires the same assets, backend, world size and update settings")
    state = torch.load(path / f"rank-{backend.rank}.pt", map_location="cpu", weights_only=True, mmap=True)
    if state["step"] != manifest["step"] or state["rank"] != backend.rank:
        raise ValueError("Checkpoint rank or step mismatch")
    if cfg["model"] == "fastwam":
        groups = state["optimizer"]["param_groups"]
        keys = ("betas", "weight_decay", "eps", "foreach")
        if (len(groups) != len(optimizer.param_groups)
                or any(old.get(k) != new[k] for old, new in zip(groups, optimizer.param_groups) for k in keys)):
            raise ValueError("FastWAM optimizer mismatch. Check model_args.adam_beta2 (legacy default 0.999)")
    target = model.state_dict()
    if target.keys() != state["model"].keys():
        raise ValueError("Checkpoint model keys differ")
    for key, tensor in target.items():
        shard = local(tensor)
        saved = state["model"][key]
        if shard.shape != saved.shape or shard.dtype != saved.dtype:
            raise ValueError(f"Checkpoint mismatch for {key}")
        shard.copy_(saved)
    opt = state["optimizer"]
    optimizer.load_state_dict(opt)
    torch.set_rng_state(state["torch_rng"])
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    if backend.api:
        backend.api.set_rng_state(state["device_rng"])
    return state["step"]


def export(recipe, backend: Backend, model: torch.nn.Module, output: Path, step: int) -> None:
    """Collect one tensor at a time and only materialize a full CPU state on rank zero."""
    state = {}
    for name, tensor in model.state_dict().items():
        value = tensor.full_tensor() if hasattr(tensor, "full_tensor") else tensor
        if backend.rank == 0:
            state[name] = value.detach().cpu().contiguous()
    if backend.rank == 0:
        stage = output / ".exporting"
        stage.mkdir()
        recipe.export(state, stage, step)
        stage.rename(output / "export")
    backend.gather(step)
