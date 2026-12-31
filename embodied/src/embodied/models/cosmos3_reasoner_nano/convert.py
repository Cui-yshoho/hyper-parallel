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

"""Recover a complete Nano Reasoner snapshot from a local NVIDIA OmniMoT DCP."""

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import torch
import torch.distributed.checkpoint as dcp


def source_key(name: str) -> str:
    """Invert the NVIDIA VLM conversion for the dense text and vision pathways."""
    if name.startswith("model.visual."):
        return "net.language_model." + name.removeprefix("model.")
    if name.startswith("model.language_model."):
        return "net.language_model.model." + name.removeprefix("model.language_model.")
    if name == "lm_head.weight":
        return "net.language_model.lm_head.weight"
    raise ValueError(f"Unknown Nano parameter: {name}")


def convert(checkpoint: Path, snapshot: Path, output: Path) -> None:
    """Read only the required tensors. Never fill missing keys from an untrained model."""
    from transformers import Qwen3VLConfig

    from ..modeling_qwen3_vl import Qwen3VLForConditionalGeneration

    if output.exists():
        raise FileExistsError(output)
    config = json.loads((snapshot / "config.json").read_text())
    if config.pop("model_type") != "cosmos3_omni" or config["text_config"]["model_type"] != "qwen3_vl_text":
        raise ValueError("Expected a Cosmos3-Nano snapshot")
    config.pop("model")
    config.pop("architectures")
    with torch.device("meta"):
        model = Qwen3VLForConditionalGeneration(Qwen3VLConfig(**config))
    expected = model.state_dict()
    inventory = dcp.FileSystemReader(checkpoint).read_metadata().state_dict_metadata
    names = {key: source_key(key) for key in expected}
    for key, source in names.items():
        if source not in inventory or expected[key].shape != inventory[source].size:
            raise ValueError(f"Missing or incompatible DCP tensor: {source}")
    tensors = {source: torch.empty(expected[key].shape, dtype=torch.bfloat16) for key, source in names.items()}
    dcp.load(tensors, checkpoint_id=checkpoint, no_dist=True)
    model.load_state_dict({key: tensors[source] for key, source in names.items()}, strict=True, assign=True)
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "snapshot"
        model.save_pretrained(stage)
        for name in ("tokenizer_config.json", "tokenizer.json", "video_preprocessor_config.json",
                     "preprocessor_config.json", "chat_template.json", "vocab.json", "merges.txt",
                     "generation_config.json"):
            shutil.copyfile(snapshot / name, stage / name)
        stage.rename(output)


def main() -> None:
    """Convert a DCP model directory and matching snapshot metadata to local HF format."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    convert(args.checkpoint, args.snapshot, args.output)


if __name__ == "__main__":
    main()
