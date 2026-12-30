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

"""Map a global DROID update position to one of the rank-local episode streams."""

from itertools import groupby
import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from .processor import build_reader, prepare


FRAMING = ("This video contains concatenated views from multiple camera perspectives. "
           "The top row is from the wrist-mounted camera. The bottom row contains two horizontally "
           "concatenated third-person perspective views of the scene from opposite sides, with the robot visible.")


def prompt(task, action):
    """Describe the three cameras and idle stretches of at least three frames at 15 Hz."""
    delta = torch.diff(action, dim=0, prepend=action[:1]).abs()
    idle = (delta[:, :7].amax(1) < 0.005 / 15) & (delta[:, 7] < 0.01)
    count = sum(n for flag, run in groupby(idle.tolist()) if flag and (n := len(list(run))) >= 3)
    task = task.strip()
    if not task.endswith((".", "!", "?")):
        task += "."
    return json.dumps(dict(cinematography=dict(framing=FRAMING),
                           actions=[dict(time="0:00-0:02", description=task, idle_frame=f"{count} out of 33.")],
                           duration="2s", fps=15., resolution=dict(H=544, W=736), aspect_ratio="4,3"))


class Droid:
    """Read complete windows in NVIDIA's shuffled episode order without a streaming cursor."""

    def __init__(self, root: Path, tokenizer: Path, steps: int, rank: int, size: int, seed: int):
        from transformers import AutoTokenizer

        self.data = build_reader(root)
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer, local_files_only=True)
        self.seed = seed
        self.size = size
        self.rank = rank
        self.length = steps * size
        episodes = self.data.meta.episodes
        ids = torch.randperm(len(episodes), generator=torch.Generator().manual_seed(seed)).tolist()
        train = ids[round(len(ids) * .03):]
        spans = [(int(episodes[i]["dataset_from_index"]), int(episodes[i]["length"]) - 32) for i in train]
        spans = [(start, length) for start, length in spans if length > 0]
        if len(spans) < size:
            raise ValueError("DROID needs at least one complete training episode per rank")
        self.windows = []
        epoch = 0
        while len(self.windows) < steps:
            order = torch.randperm(len(spans), generator=torch.Generator().manual_seed(seed + epoch)).tolist()
            for i in order[rank::size]:
                start, length = spans[i]
                self.windows.extend(range(start, start + min(length, steps - len(self.windows))))
                if len(self.windows) == steps:
                    break
            epoch += 1

    def __len__(self):
        return self.length

    def __getitem__(self, position):
        step, rank = divmod(position, self.size)
        if rank != self.rank or not 0 <= step < len(self.windows):
            raise IndexError(position)
        sample = self.data[self.windows[step]]
        data = prepare(sample)
        # The original loader buffers one example before the first rank-specific seed.
        caption_seed = self.seed if step == 0 else self.seed + position
        task = random.Random(caption_seed).choice(sample["task"].split(" | "))
        text = prompt(task, data["action"])
        tokens = self.tokenizer.apply_chat_template([dict(role="user", content=text)], tokenize=True,
                                                    add_generation_prompt=True, return_dict=False, add_vision_id=False)
        return dict(step=step, video=F.pad(data["video"], (0, 96, 0, 4), mode="reflect"),
                    action=F.pad(data["action"], (0, 56)), text_token_ids=torch.tensor(tokens),
                    episode_index=int(sample["episode_index"]), frame_index=int(sample["frame_index"]))


def encode(vae, video, mean, scale):
    """Preserve Wan's causal state across the 1, 24 and 8 frame encoder calls."""
    from diffusers.models.autoencoders.autoencoder_kl_wan import patchify

    pixels = video.unsqueeze(0).float().div_(127.5).sub_(1.).bfloat16()
    x = patchify(pixels, 2)
    vae.clear_cache()
    try:
        chunks = []
        for frames in (x[:, :, :1], x[:, :, 1:25], x[:, :, 25:]):
            features = vae.encoder(frames, feat_cache=vae._enc_feat_map, feat_idx=[0])
            chunks.append((vae.quant_conv(features)[:, :48] - mean) * scale)
        return torch.cat(chunks, 2)[0, :, :, :33, :40].contiguous().float()
    finally:
        vae.clear_cache()


def noise(vision, action, step, rank):
    """Draw one shifted flow time, then video and action noise from a separate stream."""
    seed = step * 65536 + rank
    u = torch.rand((1,), generator=torch.Generator().manual_seed(seed))
    t = 1 - u - 1.29 * ((torch.pi / 2 * u).cos().square() - 1 + u)
    t = t.to(vision.device)
    level = 5 * t / (1 + 4 * t)
    rng = torch.Generator(device=vision.device).manual_seed(seed + 32768)

    def mix(x, sigma):
        eps = torch.randn(x.shape, device=x.device, generator=rng)
        return (eps * sigma + x * (1 - sigma)).bfloat16(), eps - x

    video, video_target = mix(vision, level * (torch.arange(9, device=vision.device) > 0)[:, None, None])
    controls, action_target = mix(action, level * (torch.arange(33, device=vision.device) > 0)[:, None])
    controls[:, 8:] = 0
    return video, controls, level, video_target, action_target
