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

"""Reload one exported model in a clean process and check for invalid parameters."""

import argparse
import json
import os
from importlib import import_module
from pathlib import Path

import torch


def reload_model(model: str, path: Path, *, wan_path: Path | None = None,
                 n_action_steps: int | None = None) -> torch.nn.Module:
    """Load a complete native export, including GR00T processor configuration."""
    if n_action_steps is not None and (model != "groot_n17" or n_action_steps < 1):
        raise ValueError("n_action_steps requires GR00T and a positive execution horizon")
    if model == "smoke":
        policy = import_module("embodied.models.smoke").Policy(8, 4)
        policy.load_state_dict(torch.load(path / "policy.pt", map_location="cpu", weights_only=True))
    elif model in ("groot_n17", "pi05"):
        if model == "pi05":
            policy = import_module("embodied.models.pi05.model").load_policy(path)
        else:
            cls = import_module("lerobot.policies.groot.modeling_groot").GrootPolicy
            # LeRobot cannot parse an exported NPU device. The caller places the reloaded policy.
            overrides = ["--device=cpu"]
            if n_action_steps is not None:
                overrides.append(f"--n_action_steps={n_action_steps}")
            config = import_module("lerobot.configs.policies").PreTrainedConfig.from_pretrained(
                path, local_files_only=True, cli_overrides=overrides,
            )
            policy = cls.from_pretrained(path, config=config, local_files_only=True, strict=True)
            if (path / "isaac_numerics").is_file():
                import_module("embodied.models.groot_n17.isaac").use_isaac_numerics(policy)
            if n_action_steps is not None and policy.chunk_inference_spec().execution_steps != n_action_steps:
                raise ValueError("Requested execution horizon is unsupported by this checkpoint")
        factory = import_module("lerobot.policies.factory")
        factory.make_pre_post_processors(policy_cfg=policy.config, pretrained_path=str(path))
    elif model == "fastwam":
        if wan_path is None and os.getenv("ASSET_ROOT"):
            wan_path = Path(os.environ["ASSET_ROOT"]) / "hf_weights/Wan2.2-TI2V-5B"
        if not wan_path or not wan_path.is_dir():
            raise ValueError("FastWAM needs --wan-path or ASSET_ROOT for the frozen Wan encoders")
        adapter = import_module("embodied.models.fastwam.model")
        policy, _, _ = adapter.load_export(path, wan_path, torch.device("cpu"))
    elif model == "cosmos3_reasoner_edge":
        policy = import_module("embodied.models.cosmos3_reasoner_edge.backbone").load_edge(path)
    elif model == "cosmos3_reasoner_nano":
        from transformers import Qwen3VLForConditionalGeneration

        policy, info = Qwen3VLForConditionalGeneration.from_pretrained(
            path, local_files_only=True, dtype=torch.float32, attn_implementation="sdpa", output_loading_info=True,
        )
        if any(info.values()):
            raise ValueError(f"Incomplete Cosmos3-Nano export: {info}")
    elif model in ("openwam_alpha", "cosmos3_edge"):
        module = "openwam_alpha.checkpoint" if model == "openwam_alpha" else "cosmos3_edge.model"
        loader = import_module(f"embodied.models.{module}")
        policy, _ = loader.load_architecture(path)
    else:
        raise ValueError(f"No reload adapter for {model}")
    return policy.eval()


def main() -> None:
    """Verify deployment artifacts without initializing a training backend."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["smoke", "groot_n17", "openwam_alpha", "cosmos3_edge", "pi05", "fastwam",
                                          "cosmos3_reasoner_edge", "cosmos3_reasoner_nano"])
    parser.add_argument("path", type=Path)
    parser.add_argument("--wan-path", type=Path, help="Local Wan2.2 encoders for FastWAM")
    args = parser.parse_args()
    policy = reload_model(args.model, args.path.resolve(), wan_path=args.wan_path)
    count = 0
    for name, value in policy.named_parameters():
        if not torch.isfinite(value.detach()).all():
            raise ValueError(f"Nonfinite parameter: {name}")
        count += value.numel()
    if not count:
        raise ValueError("Empty export")
    print(json.dumps({"status": "reloaded", "model": args.model, "parameters": count}))


if __name__ == "__main__":
    main()
