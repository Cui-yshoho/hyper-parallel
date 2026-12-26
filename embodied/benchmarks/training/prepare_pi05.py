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

"""Prepare an offline LeRobot π0.5 reference without modifying the original dataset."""

import argparse
import json
import os
from pathlib import Path

import torch

from embodied.config import check_assets, load_config


def link_dataset(source: Path, destination: Path) -> None:
    """Link the same episodes and add missing quantile metadata for LeRobot."""
    source = source.resolve()
    stats = json.loads((source / "meta/stats.json").read_text(encoding="utf-8"))
    recipe = json.loads((source / "meta/pi05_stats.json").read_text(encoding="utf-8"))
    for field in ("action", "observation.state"):
        for key in ("q01", "q99"):
            values = recipe[field][key]
            if not values or stats[field].setdefault(key, values) != values:
                raise ValueError(f"Conflicting or empty quantiles for {field}.{key}")
    destination.mkdir(parents=True, exist_ok=False)
    for item in source.iterdir():
        if item.name != "meta":
            (destination / item.name).symlink_to(item)
    meta = destination / "meta"
    meta.mkdir()
    for item in (source / "meta").iterdir():
        if item.name != "stats.json":
            (meta / item.name).symlink_to(item)
    (meta / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    """Convert initial policy weights on the host and write a separate benchmark asset root."""
    from embodied.models.pi05.model import Recipe

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output.resolve()
    source = Path(os.environ["ASSET_ROOT"]).resolve()
    config = load_config("pi05", [])
    check_assets(config)
    if output.is_relative_to(source / "data") or output.is_relative_to(source / "hf_weights"):
        parser.error("Use a new directory outside data and hf_weights")
    output.mkdir(parents=True, exist_ok=False)
    (output / "hf_weights").symlink_to(source / "hf_weights")
    link_dataset(Path(config["data"]["path"]), output / "data/LIBERO_LeRobot_v3/libero_spatial")
    recipe = Recipe(config, torch.device("cpu"))
    weights = output / "lerobot_pi05"
    weights.mkdir()
    recipe.export(recipe.model.state_dict(), weights, 0)
    print(f"ASSET_ROOT={output}")
    print(f"LEROBOT_PI05_PATH={weights}")


if __name__ == "__main__":
    main()
