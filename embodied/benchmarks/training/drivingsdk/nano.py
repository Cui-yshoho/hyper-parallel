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

"""Run the DrivingSDK-patched Cosmos pipeline on the eight-rank DROID action task."""

import argparse
import json
import os
import subprocess
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

from benchmarks.training import cosmos3_nano as bench
from benchmarks.training.adapters.cosmos_npu import configure
from benchmarks.training.drivingsdk import COMMITS
from benchmarks.training.adapters import cosmos_droid as model


def _initialize(toml):
    # The optional Cosmos runtime must load after transfer_to_npu in the worker.
    from cosmos_framework.configs.toml_config.sft_config import load_experiment_from_toml
    from cosmos_framework.utils import distributed
    from cosmos_framework.utils.context_managers import distributed_init

    cfg = load_experiment_from_toml(str(toml), extra_overrides=[])
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("cpu:gloo,npu:hccl")
    with distributed_init():
        distributed.init()
    return configure(cfg)


def _recipe(cfg, steps, checkpoint):
    # Only the legacy Cosmos checkout provides this factory.
    from cosmos_framework.utils.lazy_config import instantiate

    # This version initializes frequency buffers in the pipeline and has no separate executor.
    pipeline = instantiate(cfg.model)
    pipeline.on_train_start(torch.contiguous_format)
    frequencies = model.frequency_signature(pipeline.net)
    model.restore(pipeline, checkpoint, cfg.checkpoint.keys_to_skip_loading)
    objective = model.Objective(pipeline, pipeline)
    dataset = model.PackedWindows(instantiate(cfg.dataloader_train), steps)
    return SimpleNamespace(
        model=objective, frequencies=frequencies, dataset=dataset, update=model.Optimizer(objective, cfg)
    )


def main() -> None:
    """Use the regular DROID timing and work counters with the pinned legacy pipeline API."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    os.environ["COSMOS_DEVICE"] = "npu"
    # Install the NPU compatibility hooks only in the isolated Cosmos worker.
    import_module("torch_npu.contrib.transfer_to_npu")
    from cosmos_framework.utils import misc

    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(misc.__file__).parent, text=True)
    if revision.strip() != COMMITS["cosmos"]:
        parser.error("Incorrect Cosmos Framework revision")
    root = args.output.resolve()
    if int(os.environ["RANK"]) == 0:
        root.mkdir(parents=True)
    reference = bench._reference
    history = []

    def _observe(recipe, rank, step):
        metrics = reference(recipe, rank, step, device=misc)
        history.append({key: metrics[key] for key in ("loss", "loss_action", "loss_video")})
        return metrics

    with (
        patch.object(bench, "initialize", _initialize),
        patch.object(model, "Recipe", _recipe),
        patch.object(bench, "_reference", _observe),
    ):
        bench._worker(root, "cosmos_step", args.check, 0 if args.check else 10, 2 if args.check else 50)
    if int(os.environ["RANK"]) == 0:
        (root / "losses.json").write_text(json.dumps(history, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
