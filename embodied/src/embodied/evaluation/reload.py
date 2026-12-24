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
from importlib import import_module
from pathlib import Path

import torch


def reload_model(model: str, path: Path) -> torch.nn.Module:
    """Load a complete native export, including GR00T processor configuration."""
    if model == "smoke":
        policy = import_module("embodied.models.smoke").Policy(8, 4)
        policy.load_state_dict(torch.load(path / "policy.pt", map_location="cpu", weights_only=True))
    elif model == "groot_n17":
        cls = import_module("lerobot.policies.groot.modeling_groot").GrootPolicy
        policy = cls.from_pretrained(path, local_files_only=True, strict=True)
        factory = import_module("lerobot.policies.factory")
        factory.make_pre_post_processors(policy_cfg=policy.config, pretrained_path=str(path))
    elif model == "openwam_alpha":
        loader = import_module("embodied.models.openwam_alpha.checkpoint")
        policy, _ = loader.load_architecture(path)
    else:
        raise ValueError(f"No reload adapter for {model}")
    return policy.eval()


def main() -> None:
    """Verify deployment artifacts without initializing a training backend."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["smoke", "groot_n17", "openwam_alpha"])
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    policy = reload_model(args.model, args.path.resolve())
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
