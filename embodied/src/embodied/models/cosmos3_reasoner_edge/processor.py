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

"""VideoPhy-2 SFT on pre-sampled frames using local HF components."""

import json
from pathlib import Path

import torch
from einops import rearrange
from transformers import AutoProcessor, AutoTokenizer, Qwen3VLProcessor
from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor
from transformers.models.siglip2.image_processing_siglip2_fast import Siglip2ImageProcessorFast


class EdgeProcessor(Qwen3VLProcessor):
    """Adapt the Qwen bridge to SigLIP raster patches and one timestamp per frame."""

    image_processor_class = "AutoImageProcessor"
    tokenizer_class = "AutoTokenizer"

    def _calculate_timestamps(self, indices, video_fps, merge_size=1):
        return [i / video_fps for i in indices]


def load_processor(path: Path):
    config = json.loads((path / "config.json").read_text())
    if config["model_type"] != "cosmos3_edge":
        return AutoProcessor.from_pretrained(path, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    video = json.loads((path / "video_preprocessor_config.json").read_text())
    return EdgeProcessor(image_processor=Siglip2ImageProcessorFast(), tokenizer=tokenizer,
                         video_processor=Qwen3VLVideoProcessor(**video),
                         chat_template=(path / "chat_template.jinja").read_text())


def answer_labels(ids, tokenizer):
    """Mask the question, visual tokens and role header, and retain the assistant terminator."""
    start, end = tokenizer.convert_tokens_to_ids(["<|im_start|>", "<|im_end|>"])
    header = tokenizer.encode("assistant\n", add_special_tokens=False)
    labels = torch.full_like(ids, -100)
    starts = (ids == start).nonzero().flatten().tolist()
    ends = (ids == end).nonzero().flatten().tolist()
    for left, right in zip(starts, ends, strict=True):
        offset = left + 1 + len(header)
        if ids[left + 1:offset].tolist() == header:
            if ids[offset:offset + 2].tolist() == tokenizer.convert_tokens_to_ids(["<think>", "</think>"]):
                offset += 2
            labels[offset:right + 1] = ids[offset:right + 1]
    return labels


def process(processor, sample):
    messages = sample["texts"]
    video, = [v for msg in messages for v in msg["content"] if v["type"] == "video"]
    count = len(video["video"])
    metadata = dict(fps=video["fps"], total_num_frames=count, frames_indices=list(range(count)))
    batch = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, return_dict=True,
                                          return_tensors="pt", videos_kwargs=dict(do_sample_frames=False,
                                                                                  video_metadata=metadata))
    if isinstance(processor, EdgeProcessor):
        t, h, w = batch.video_grid_thw[0].tolist()
        batch["pixel_values_videos"] = rearrange(
            batch.pixel_values_videos, "(t h w i j) (c p q) -> (t h i w j) (p q c)",
            t=t, h=h // 2, w=w // 2, i=2, j=2, c=3, p=16, q=16,
        )
    for key in ("input_ids", "attention_mask"):
        batch[key] = batch[key][0]
    batch["labels"] = answer_labels(batch.input_ids, processor.tokenizer)
    return batch
