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

"""VideoPhy-2 single-video dialogs in the NVIDIA local SFT format."""

import json
from pathlib import Path


def decode_video(path: Path) -> tuple[list, float]:
    """Use the VideoPhy-2 frame indices and effective rate with a CPU PyAV decoder."""
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate or 30)
        stride = max(1, round(fps / 2))
        count = stream.frames
        if not count:
            count = sum(1 for _ in container.decode(stream))
            container.seek(0)
        indices = range(0, count, stride)
        if len(indices) > 32:
            indices = [indices[int(i * (len(indices) / 32))] for i in range(32)]
        selected = set(indices)
        frames = []
        for index, frame in enumerate(container.decode(stream)):
            if index in selected:
                frames.append(frame.to_image())
                if len(frames) == len(indices):
                    break
    if not frames or len(frames) != len(indices):
        raise ValueError(f"Incomplete VideoPhy-2 video: {path}")
    return frames, len(frames) * fps / count


class VideoDialogs:
    """Map WorldTrainer sample indices to a video and its annotated conversation."""

    def __init__(self, root: Path):
        self.root = root
        self.rows = json.loads((root / "meta.json").read_text(encoding="utf-8"))
        if not isinstance(self.rows, list) or not self.rows:
            raise ValueError("Expected a nonempty VideoPhy-2 meta.json list")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        path = self.root / row["conversation"]
        messages = json.loads(path.read_text(encoding="utf-8"))["conversations"]
        videos = [item for msg in messages if msg["role"] == "user" for item in msg["content"]
                  if isinstance(item, dict) and item.get("type") == "video"]
        if len(videos) != 1 or videos[0].get("video") != "video_0":
            raise ValueError(f"Expected one video_0 in {path}")
        if not any(msg["role"] == "assistant" and any(item.get("type") == "text" and item["text"].strip()
                   for item in msg["content"]) for msg in messages):
            raise ValueError(f"Missing assistant answer in {path}")
        videos[0]["video"], videos[0]["fps"] = decode_video(self.root / row["media"])
        return {"texts": messages}
