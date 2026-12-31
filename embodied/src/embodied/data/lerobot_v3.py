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

"""Read local LeRobot v3 Parquet and RGB windows without importing the LeRobot training package."""

from bisect import bisect_right
from itertools import accumulate
import json
from pathlib import Path
from types import SimpleNamespace

import torch


def _frames(path, times, tolerance):
    """Seek once per camera and match presentation timestamps, including repeated end frames."""
    import av

    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        video.seek(round(times[0] / stream.time_base) - 1, stream=stream)
        frames = []
        for frame in video.decode(stream):
            if frame.pts is None:
                continue
            timestamp = float(frame.pts * stream.time_base)
            while len(frames) < len(times) and abs(timestamp - times[len(frames)]) <= tolerance:
                frames.append(torch.from_numpy(frame.to_ndarray(format="rgb24")))
            if len(frames) == len(times):
                return torch.stack(frames).permute(0, 3, 1, 2).contiguous()
            if timestamp > times[len(frames)] + tolerance:
                break
    raise ValueError(f"Missing RGB frame at {times[len(frames)]} in {path}")


class TrajectoryDataset:
    """Map local positions to complete episodes and bound every requested offset to its episode."""

    def __init__(self, root: Path, offsets: dict, *, episodes=None, return_uint8=False, tolerance=1e-4):
        import pyarrow.parquet as pq

        self.root = root
        meta = root / "meta"
        self.info = json.loads((meta / "info.json").read_text())
        self.cameras = [key for key, spec in self.info["features"].items() if spec["dtype"] == "video"]
        self.offsets = {key: list(indexes) for key, indexes in offsets.items()}
        if not offsets or any(not ids or ids[0] < 0 or ids != sorted(ids) for ids in self.offsets.values()):
            raise ValueError("Expected sorted nonnegative frame offsets")
        self.return_uint8 = return_uint8
        self.tolerance = tolerance
        self.steps = max(ids[-1] for ids in self.offsets.values()) + 1
        dataset = pq.ParquetDataset(meta / "episodes")
        columns = [key for key in dataset.schema.names if not key.startswith("stats/")]
        rows = sorted(dataset.read(columns=columns).to_pylist(), key=lambda row: row["episode_index"])
        if episodes is not None:
            selected = set(episodes)
            rows = [row for row in rows if row["episode_index"] in selected]
            if len(rows) != len(selected):
                raise ValueError("Missing or duplicate episode in LeRobot metadata")
        stats = meta / "stats.json"
        self.meta = SimpleNamespace(episodes=rows, stats=json.loads(stats.read_text()) if stats.exists() else {})
        self.ends = list(accumulate(row["length"] for row in rows))
        tasks = pq.read_table(meta / "tasks.parquet")
        names = tasks["task" if "task" in tasks.column_names else "__index_level_0__"].to_pylist()
        self.tasks = dict(zip(tasks["task_index"].to_pylist(), names, strict=True))
        self._path = self._shard = None

    def __getstate__(self):
        # Each spawned worker opens its own shard lazily.
        return dict(vars(self), _path=None, _shard=None)

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def _window(self, episode, frame):
        import pyarrow.parquet as pq

        path = self.root / self.info["data_path"].format(
            chunk_index=episode["data/chunk_index"], file_index=episode["data/file_index"],
        )
        if path != self._path:
            self._shard = pq.read_table(path)
            self._path = path
        index = episode["dataset_from_index"] + frame
        offset = index - self._shard["index"][0].as_py()
        count = min(self.steps, episode["length"] - frame)
        rows = self._shard.slice(offset, count).to_pylist()
        if len(rows) != count or any(row["episode_index"] != episode["episode_index"] or row["index"] != index + i
                                     for i, row in enumerate(rows)):
            raise ValueError(f"Invalid trajectory window at {path}, index {index}")
        return rows

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        i = bisect_right(self.ends, index)
        episode = self.meta.episodes[i]
        rows = self._window(episode, index - (self.ends[i - 1] if i else 0))
        item = {key: torch.as_tensor(value) for key, value in rows[0].items() if key in self.info["features"]}
        item["task"] = self.tasks[rows[0]["task_index"]]
        for key, offsets in self.offsets.items():
            item[key + "_is_pad"] = torch.tensor([j >= len(rows) for j in offsets])
            if key not in self.cameras:
                item[key] = torch.as_tensor([rows[min(j, len(rows) - 1)][key] for j in offsets])
        for key in self.cameras:
            prefix = f"videos/{key}/"
            path = self.root / self.info["video_path"].format(
                video_key=key, chunk_index=episode[prefix + "chunk_index"], file_index=episode[prefix + "file_index"],
            )
            start = episode[prefix + "from_timestamp"]
            times = [start + rows[min(j, len(rows) - 1)]["timestamp"] for j in self.offsets.get(key, [0])]
            rgb = _frames(path, times, self.tolerance)
            if key not in self.offsets:
                rgb = rgb[0]
            item[key] = rgb if self.return_uint8 else rgb.float() / 255.
        return item
