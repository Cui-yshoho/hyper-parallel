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
"""Export a HyperParallel FastWAM DCP checkpoint in native FastWAM format."""

import argparse
import logging
import shutil
from pathlib import Path

import torch

from hyper_parallel.core.distributed_checkpoint.metadata import TensorStorageMetadata
from hyper_parallel.evaluation.export import load_policy_state, open_training_checkpoint, stage_policy_export

logger = logging.getLogger(__name__)


def export_fastwam(
    training_checkpoint: Path, base_checkpoint: Path, model_config: Path, data_config: Path,
    stats_file: Path, output_dir: Path, step: int,
) -> None:
    """Consolidate trained experts and attach the inference configuration and statistics."""
    if step < 1:
        raise ValueError("Export step must be positive")
    with stage_policy_export(output_dir) as staged:
        reader = open_training_checkpoint(training_checkpoint)
        metadata = reader.load_metadata().state_dict_metadata
        template = torch.load(base_checkpoint, map_location="cpu", weights_only=True, mmap=True)
        payload = {"step": step, "torch_dtype": "torch.bfloat16"}
        state_dict = {}
        for component in ("mot", "proprio_encoder"):
            prefix = f"model.policy.{component}."
            reference = template[component]
            entries = {key.removeprefix(prefix): value for key, value in metadata.items() if key.startswith(prefix)}
            if entries.keys() != reference.keys():
                missing = sorted(reference.keys() - entries.keys())
                extra = sorted(entries.keys() - reference.keys())
                raise ValueError(f"FastWAM {component} checkpoint keys differ. missing={missing}, extra={extra}")

            tensors = {}
            for name, weight in reference.items():
                entry = entries[name]
                if (not isinstance(entry, TensorStorageMetadata) or entry.size != weight.shape
                        or entry.properties.dtype.removeprefix("torch.") != str(weight.dtype).removeprefix("torch.")):
                    raise ValueError(f"FastWAM checkpoint shape or dtype differs for {component}.{name}")
                tensor = torch.empty_like(weight)
                tensors[name] = tensor
                state_dict[f"policy.{component}.{name}"] = tensor
            payload[component] = tensors
        load_policy_state(reader, state_dict)
        torch.save(payload, staged / "model.pt")
        shutil.copyfile(model_config, staged / "model_config.yaml")
        shutil.copyfile(data_config, staged / "data_config.yaml")
        shutil.copyfile(stats_file, staged / "dataset_stats.json")
    logger.info("Exported %d FastWAM tensors to %s", len(state_dict), output_dir)


def main(argv: list[str] | None = None) -> None:
    """Read export paths and publish the native checkpoint bundle."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("training-checkpoint", "base-checkpoint", "model-config", "data-config", "stats-file", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--step", type=int, required=True)
    args = parser.parse_args(argv)
    export_fastwam(
        args.training_checkpoint, args.base_checkpoint, args.model_config, args.data_config,
        args.stats_file, args.output_dir, args.step,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
