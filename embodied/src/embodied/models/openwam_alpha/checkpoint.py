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


"""Strict local OpenWAM checkpoints, with original tensor names on export."""

from pathlib import Path

from omegaconf import OmegaConf
from safetensors.torch import load_file


def latest(path):
    files = {int(p.stem.split("_")[-1]): p for p in path.glob("checkpoint_step_*.safetensors")
             if p.stem.removeprefix("checkpoint_step_").isdigit()}
    if not files:
        raise FileNotFoundError(f"No numbered OpenWAM checkpoint in {path}")
    return files[max(files)]


def load_architecture(path: Path) -> tuple:
    """Bind a complete tensor manifest to meta modules without random initialization."""
    cfg = OmegaConf.load(path / "config.yaml")
    if cfg.model.architecture.framework != "dual_system":
        raise ValueError("Expected an OpenWAM-α dual-system export")
    from ..wan.encoders import vae_key
    from .alpha import Alpha

    net = Alpha(cfg.model, path)
    state = load_file(latest(path))
    prefix = "video_backbone.vae.model."
    names = {vae_key(k[len(prefix):]): k[len(prefix):] for k in state if k.startswith(prefix)}
    for target, source in names.items():
        state["video_backbone.vae." + target] = state.pop(prefix + source)
    if any(k.startswith(prefix) for k in state):
        raise ValueError("Duplicate Wan VAE keys")
    net.vae_names = names
    net.load_state_dict(state, strict=True, assign=True)

    # Keep historical trainer snapshots and exported weights in the same namespace.
    def save_names(module, tensors, prefix, metadata):
        for local, original in names.items():
            tensors[prefix + "model." + original] = tensors.pop(prefix + local)

    def load_names(module, tensors, prefix, *args):
        for local, original in names.items():
            key = prefix + "model." + original
            if key in tensors:
                tensors[prefix + local] = tensors.pop(key)

    net.video_backbone.vae.register_state_dict_post_hook(save_names)
    net.video_backbone.vae.register_load_state_dict_pre_hook(load_names)
    net.video_backbone.vae.requires_grad_(False)
    net.video_backbone.text_encoder.requires_grad_(False)
    return net, cfg
