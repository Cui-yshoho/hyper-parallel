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
"""Convert a HyperParallel GR00T DCP checkpoint to a local LeRobot policy."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch

from hyper_parallel.evaluation.export import open_training_checkpoint, restore_policy_model, stage_policy_export

from hyper_parallel.trainer.config.parser import load_training_config
from hyper_parallel.data.embodied.processor import build_policy_processors

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> None:
    """Load the model shards on CPU and save the official policy and processors.

    Args:
        argv: Optional command-line arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True, help="Original NVIDIA GR00T N1.7 checkpoint directory")
    parser.add_argument("--processor-dir", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--dataset-repo", default="nvidia/LIBERO_LeRobot_v3")
    parser.add_argument("--embodiment-tag", default="libero_sim")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.output_dir.exists():
        parser.error(f"Output directory already exists: {args.output_dir}")
    try:
        reader = open_training_checkpoint(args.training_checkpoint)
    except FileNotFoundError:
        parser.error(f"Expected a completed HyperParallel DCP checkpoint at {args.training_checkpoint}")

    recipe = Path(__file__).resolve().parents[1] / "hyper_parallel/models/groot_n17/recipes/libero_spatial.yaml"
    overrides = {
        "model.loader.factory.config.checkpoint": args.checkpoint,
        "model.loader.factory.config.config_overrides": {
            "base_model_path": str(Path(args.checkpoint).resolve()), "embodiment_tag": args.embodiment_tag,
            "use_flash_attention": False, "optimizer_fused": False,
        },
        "model.loader.factory.dataset_meta.dataset_root": args.dataset_root,
        "model.loader.factory.dataset_meta.dataset_repo": args.dataset_repo,
    }
    training = load_training_config(recipe, [f"--{key}={json.dumps(value)}" for key, value in overrides.items()])
    model = training.model.loader.build(device=torch.device("cpu"))
    restore_policy_model(reader, model)
    preprocessor, postprocessor = build_policy_processors(
        model.policy.config, dataset_meta=model.policy.config._runtime_dataset_meta,  # pylint: disable=protected-access
        pretrained_path=args.checkpoint,
        preprocessor_overrides={"groot_n1_7_vlm_encode_v1": {"model_name": str(Path(args.processor_dir).resolve())}},
    )

    with stage_policy_export(args.output_dir) as staged:
        model.policy.save_pretrained(staged)
        preprocessor.save_pretrained(staged)
        postprocessor.save_pretrained(staged)
    logger.info("Exported LeRobot policy and processors to %s", args.output_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
