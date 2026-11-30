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
"""Export a HyperParallel π0.5 DCP checkpoint as a local LeRobot policy."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch
from transformers.initialization import no_init_weights

from hyper_parallel.evaluation.export import open_training_checkpoint, restore_policy_model, stage_policy_export
from hyper_parallel.trainer.config.parser import load_training_config
from hyper_parallel.data.embodied.processor import build_policy_processors

logger = logging.getLogger(__name__)


def export_pi05(
    training_checkpoint: Path, base_checkpoint: Path, tokenizer_dir: Path, stats_file: Path, output_dir: Path,
) -> None:
    """Consolidate the training model and package its original normalization pipeline.

    Args:
        training_checkpoint: Completed training checkpoint directory.
        base_checkpoint: Original policy configuration directory.
        tokenizer_dir: Local tokenizer assets.
        stats_file: Training normalization statistics.
        output_dir: Destination for the exported policy and processors.
    """
    if output_dir.exists():
        raise FileExistsError(output_dir)
    reader = open_training_checkpoint(training_checkpoint)
    recipe = Path(__file__).resolve().parents[1] / "hyper_parallel/models/pi05/recipes/libero_spatial.yaml"
    overrides = {
        "model.loader.factory.config.checkpoint": str(base_checkpoint),
        "model.loader.factory.config.config_overrides.text_tokenizer_name": str(tokenizer_dir.expanduser().resolve()),
    }
    training = load_training_config(recipe, [f"--{key}={json.dumps(value)}" for key, value in overrides.items()])
    config = training.model.loader.factory.config.build()
    preprocessor, postprocessor = build_policy_processors(config, stats_file=stats_file)
    loader = training.model.loader.replace(
        factory=training.model.loader.factory.replace(config=config), weights=None,
    )
    # DCP supplies the complete model, including the replicated backbone.
    with no_init_weights():
        model = loader.build(device=torch.device("cpu"))
    restore_policy_model(reader, model)
    # Transformers normally ties the embedding and LM head during initialization.
    model.policy.model.paligemma_with_expert.paligemma.tie_weights(recompute_mapping=False)

    with stage_policy_export(output_dir) as staging:
        model.policy.save_pretrained(staging)
        preprocessor.save_pretrained(staging)
        postprocessor.save_pretrained(staging)
    logger.info("Exported π0.5 policy and processors to %s", output_dir)


def main(argv: list[str] | None = None) -> None:
    """Resolve the local training assets and export a LeRobot policy.

    Args:
        argv: Optional command-line arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-checkpoint", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--stats-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    export_pi05(args.training_checkpoint, args.base_checkpoint, args.tokenizer_dir, args.stats_file, args.output_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
