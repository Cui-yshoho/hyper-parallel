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

"""Two-camera LIBERO inputs, PaliGemma prompts and reversible action normalization."""

import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer


class Processor:
    """Use the same quantiles at training, evaluation and after export."""

    def __init__(self, tokenizer: Path, stats: dict, length: int):
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer, local_files_only=True, padding_side="right")
        self.length = length
        self.stats = {f"{name}.{q}": torch.as_tensor(stats[name][q], dtype=torch.float32)
                      for name in ("action", "observation.state") for q in ("q01", "q99")}

    def scale(self, name, x, inverse=False):
        low, high = (self.stats[f"{name}.{q}"].to(x) for q in ("q01", "q99"))
        span = high - low
        span = torch.where(span == 0, 1e-8, span)
        if inverse:
            return (x + 1.) * span / 2. + low
        return 2. * (x - low) / span - 1.

    def __call__(self, batch: dict) -> dict:
        result = {"next.reward": 0., "next.done": False, "next.truncated": False, "info": {}, **batch}
        if "observation.images.wrist_image" in result:
            result["observation.images.image2"] = result.pop("observation.images.wrist_image")
        if not {"observation.images.image", "observation.images.image2"} <= result.keys():
            raise ValueError("Expected both LIBERO camera views")
        if "action" in batch:
            result["action"] = self.scale("action", batch["action"])
        state = self.scale("observation.state", batch["observation.state"])
        result["observation.state"] = state
        bins = np.digitize(state.cpu().numpy(), np.linspace(-1, 1, 257)[:-1]) - 1
        prompts = []
        for task, row in zip(batch["task"], bins, strict=True):
            task = task.strip().replace("_", " ").replace("\n", " ")
            prompts.append(f"Task: {task}, State: {' '.join(map(str, row))};\nAction: ")
        encoded = self.tokenizer(prompts, padding="max_length", max_length=self.length,
                                 truncation=True, return_tensors="pt")
        result["task"] = prompts
        result["observation.language.tokens"] = encoded.input_ids
        result["observation.language.attention_mask"] = encoded.attention_mask.bool()
        return result

    def decode(self, actions):
        return self.scale("action", actions, inverse=True)

    def save(self, path: Path, config: dict):
        """Keep the portable processor files readable by both runtimes."""
        self.tokenizer.save_pretrained(path / "tokenizer")
        normal = dict(norm_map=dict(VISUAL="IDENTITY", STATE="QUANTILES", ACTION="QUANTILES"), eps=1e-8)
        for kind, idx, op in (("pre", 3, "normalizer"), ("post", 0, "unnormalizer")):
            name = f"policy_{kind}processor"
            features = dict(config["output_features"])
            if kind == "pre":
                features.update(config["input_features"])
            state = f"{name}_step_{idx}_{op}_processor.safetensors"
            save_file(self.stats, path / state)
            scale = dict(registry_name=f"{op}_processor", config=dict(**normal, features=features), state_file=state)
            if kind == "pre":
                steps = [
                    dict(registry_name="rename_observations_processor",
                         config=dict(rename_map={"observation.images.wrist_image": "observation.images.image2"})),
                    dict(registry_name="to_batch_processor", config={}),
                    dict(registry_name="relative_actions_processor", config=dict(enabled=False)), scale,
                    dict(registry_name="pi05_prepare_state_tokenizer_processor_step", config={}),
                    dict(registry_name="tokenizer_processor", config=dict(tokenizer_name="tokenizer",
                         padding="max_length", max_length=self.length, padding_side="right"),
                         artifacts=dict(tokenizer_name="tokenizer")),
                ]
            else:
                steps = [scale, dict(registry_name="absolute_actions_processor", config=dict(enabled=False))]
            steps.append(dict(registry_name="device_processor", config=dict(device="cpu")))
            (path / f"{name}.json").write_text(json.dumps(dict(name=name, steps=steps), indent=2))

    @classmethod
    def load(cls, path: Path):
        """Read the exported or existing LeRobot processor with no dependency on its registry."""
        steps = json.loads((path / "policy_preprocessor.json").read_text())["steps"]
        settings = {s["registry_name"]: s for s in steps}
        raw = load_file(path / settings["normalizer_processor"]["state_file"])
        stats = {name: {q: raw[f"{name}.{q}"] for q in ("q01", "q99")} for name in ("action", "observation.state")}
        token = settings["tokenizer_processor"]["config"]
        return cls(path / token["tokenizer_name"], stats, token["max_length"])
