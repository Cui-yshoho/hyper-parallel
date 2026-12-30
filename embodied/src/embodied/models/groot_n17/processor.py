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

"""LIBERO N1.7 state/action packing and Cosmos-Reason2 image and text processing."""

import json
import random
import re
from pathlib import Path

import cv2
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F
from transformers import AutoTokenizer, Qwen2VLImageProcessor, Qwen3VLProcessor, Qwen3VLVideoProcessor


def _crop(frame, edge, fraction, position):
    def resize(image):
        height, width = image.shape[:2]
        ratio = edge / min(height, width)
        if ratio == 1:
            return image
        return cv2.resize(image, (round(width * ratio), round(height * ratio)), interpolation=cv2.INTER_AREA)

    frame = resize(frame)
    h, w = frame.shape[:2]
    height, width = int(h * fraction), int(w * fraction)
    if position is None:
        y, x = (h - height) // 2, (w - width) // 2
    else:
        y, x = round((h - height) * position[0]), round((w - width) * position[1])
    return resize(frame[y:y + height, x:x + width])


class Processor:
    """Keep both camera crops synchronized and mask padded action coordinates."""

    def __init__(self, path, stats, packing, vision):
        self.path = Path(path)
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        tokenizer.padding_side = "left"
        self.proc = Qwen3VLProcessor(
            image_processor=Qwen2VLImageProcessor.from_pretrained(path, local_files_only=True),
            video_processor=Qwen3VLVideoProcessor.from_pretrained(path, local_files_only=True),
            tokenizer=tokenizer, chat_template=tokenizer.chat_template,
        )
        self.stats, self.packing, self.vision = stats, packing, vision
        self.training = True

    def normalize(self, name, x):
        low, high = self.stats[name + ".min"], self.stats[name + ".max"]
        span = high - low
        scaled = 2 * (x - low) / torch.where(span != 0, span, 1.) - 1
        return torch.where(span != 0, scaled, 0.).clamp(-1, 1)

    def _encode(self, cameras, language, augment):
        texts, images = [], []
        for i, task in enumerate(language):
            position = (random.random(), random.random()) if augment else None
            content = []
            for camera in cameras:
                frame = camera[i].permute(1, 2, 0)
                if frame.dtype != torch.uint8:
                    frame = (frame.clamp(0, 1) * 255).byte()
                image = _crop(frame.cpu().numpy(), self.vision["shortest_image_edge"],
                              self.vision["crop_fraction"], position)
                images.append(image)
                content.append({"type": "image", "image": image})
            content.append({"type": "text", "text": task})
            texts.append(self.proc.apply_chat_template([{"role": "user", "content": content}],
                                                       tokenize=False, add_generation_prompt=False))
        return self.proc(text=texts, images=images, padding=True, return_tensors="pt", device="cpu")

    def __call__(self, samples):
        pack = self.packing
        augment = self.training and torch.is_grad_enabled()
        batch = {"next.reward": 0., "next.done": False, "next.truncated": False, "info": {}, **samples}
        cameras = [batch.pop(k) for k in sorted(samples) if k.startswith("observation.images.")]
        state = self.normalize("observation.state", batch["observation.state"])
        if len(cameras) != 2 or state.ndim != 2 or state.shape[-1] != 8:
            raise ValueError("Expected two LIBERO views and a batched 8D state")
        state = F.pad(state[:, None], (0, pack["max_state_dim"] - state.size(-1)))
        if augment and pack["state_dropout_prob"]:
            drop = torch.tensor([random.random() < pack["state_dropout_prob"] for _ in state])
            state = state.masked_fill(drop[:, None, None], 0)
        batch["state"] = state
        batch["embodiment_id"] = torch.full((len(state),), pack["embodiment_mapping"][pack["embodiment_tag"]],
                                             dtype=torch.int32)
        if "action" in batch:
            actions = self.normalize("action", batch["action"])
            if actions.shape[1:] != (pack["valid_action_horizon"], 7):
                raise ValueError("Expected complete LIBERO action windows")
            valid = ~batch["action_is_pad"].bool()
            pad = (0, pack["max_action_dim"] - actions.size(-1), 0, pack["action_horizon"] - actions.size(1))
            batch["action"] = F.pad(actions * valid[..., None], pad)
            batch["action_mask"] = F.pad(valid[..., None].expand_as(actions).float(), pad)
        batch["language"] = [re.sub(r"[^\w\s]", "", s.lower()) for s in batch["task"]]
        batch.update(self._encode(cameras, batch["language"], augment))
        return batch

    def decode(self, actions):
        low, high = self.stats["action.min"].to(actions), self.stats["action.max"].to(actions)
        command = (actions.clamp(-1., 1.) + 1.) * 0.5 * (high - low) + low
        command[..., -1] = -(2 * command[..., -1] - 1).sign()
        return command

    def save(self, path):
        """Write the LeRobot interchange format without importing the policy registry."""
        pack = "groot_n1_7_pack_inputs_v1"
        unpack = "groot_action_unpack_unnormalize_v2"
        device = ("device_processor", {"device": "cpu", "float_dtype": None})
        pre = [("rename_observations_processor", {"rename_map": {}}), ("to_batch_processor", {}),
               (pack, self.packing), ("groot_n1_7_vlm_encode_v1", self.vision), device]
        post = [(unpack, dict(env_action_dim=7, normalize_min_max=True, clip_normalized_action=True,
                             libero_gripper_action=True, libero_gripper_binarize=True)), device]
        for name, steps in (("policy_preprocessor", pre), ("policy_postprocessor", post)):
            entries = []
            for i, (key, config) in enumerate(steps):
                entry = dict(registry_name=key, config=config)
                if key in (pack, unpack):
                    entry["state_file"] = f"{name}_step_{i}_{key}.safetensors"
                    save_file(self.stats, path / entry["state_file"])
                entries.append(entry)
            (path / f"{name}.json").write_text(json.dumps(dict(name=name, steps=entries), indent=2))

    @classmethod
    def load(cls, path):
        steps = json.loads((path / "policy_preprocessor.json").read_text())["steps"]
        by_name = {step["registry_name"]: step for step in steps}
        pack = by_name["groot_n1_7_pack_inputs_v1"]
        vision = by_name["groot_n1_7_vlm_encode_v1"]["config"]
        stats = load_file(path / pack["state_file"])
        processor = cls(vision["model_name"], stats, pack["config"], vision)
        processor.training = False
        return processor
