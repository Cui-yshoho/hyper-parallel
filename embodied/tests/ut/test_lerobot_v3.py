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

"""Local v3 windows must not read another episode when a horizon extends past the end."""

import json
import pickle

import pytest
import torch

from embodied.data.lerobot_v3 import TrajectoryDataset, _frames


@pytest.mark.parametrize("task_column", ["task", "__index_level_0__"])
def test_episode_offsets(tmp_path, monkeypatch, task_column):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    meta = tmp_path / "meta"
    (meta / "episodes").mkdir(parents=True)
    info = dict(data_path="{file_index}.parquet", video_path="{video_key}-{file_index}.mp4",
                features={"camera": {"dtype": "video"}, "action": {"dtype": "float32"}})
    (meta / "info.json").write_text(json.dumps(info))
    pq.write_table(pa.table({task_column: ["lift"], "task_index": [7]}), meta / "tasks.parquet")
    episodes = [dict(episode_index=i, length=2, dataset_from_index=4 + i * 2, **{
        "data/chunk_index": 0, "data/file_index": 1, "videos/camera/chunk_index": 0,
        "videos/camera/file_index": 2, "videos/camera/from_timestamp": i * .2,
    }) for i in range(3)]
    pq.write_table(pa.Table.from_pylist(episodes[::-1]), meta / "episodes" / "0.parquet")
    pq.write_table(pa.table(dict(index=range(4, 10), episode_index=[0, 0, 1, 1, 2, 2], task_index=[7] * 6,
                                 timestamp=[0., .1] * 3, action=[[i] for i in range(6)])), tmp_path / "1.parquet")
    calls = []

    def frames(path, times, tolerance):
        calls.append((path, times))
        return torch.full((len(times), 3, 2, 2), 255, dtype=torch.uint8)

    monkeypatch.setattr("embodied.data.lerobot_v3._frames", frames)
    reader = TrajectoryDataset(tmp_path, {"action": range(3), "camera": [0, 2]}, episodes=[1])
    assert len(reader) == 2
    sample = reader[0]
    assert sample["task"] == "lift"
    assert sample["action"].tolist() == [[2], [3], [3]]
    assert sample["action_is_pad"].tolist() == [False, False, True]
    assert sample["camera_is_pad"].tolist() == [False, True]
    assert torch.equal(sample["camera"], torch.ones(2, 3, 2, 2))
    assert calls[0][0] == tmp_path / "camera-2.mp4"
    assert calls[0][1] == pytest.approx([.2, .3])
    assert pickle.loads(pickle.dumps(reader))[1]["action"].tolist() == [[3], [3], [3]]
    with pytest.raises(IndexError):
        reader[2]
    with pytest.raises(ValueError, match="Missing"):
        TrajectoryDataset(tmp_path, {"action": [0]}, episodes=[3])
    broken = episodes[1]
    broken["dataset_from_index"] += 1
    pq.write_table(pa.Table.from_pylist(episodes), meta / "episodes" / "0.parquet")
    with pytest.raises(ValueError, match="Invalid trajectory"):
        TrajectoryDataset(tmp_path, {"action": [0, 1]}, episodes=[1])[0]


def test_frame_timestamps(tmp_path):
    av = pytest.importorskip("av")
    clip = tmp_path / "camera.mkv"
    with av.open(str(clip), "w") as output:
        stream = output.add_stream("ffv1", rate=10)
        stream.width = stream.height = 16
        stream.pix_fmt = "bgr0"
        for level in (16, 32, 48):
            pixels = torch.full((16, 16, 3), level, dtype=torch.uint8)
            output.mux(stream.encode(av.VideoFrame.from_ndarray(pixels.numpy(), format="rgb24")))
        output.mux(stream.encode())
    frames = _frames(clip, [.1, .2, .2], 1e-4)
    assert frames[:, 0, 0, 0].tolist() == [32, 48, 48]
    with pytest.raises(ValueError, match="Missing RGB frame"):
        _frames(clip, [.15], 1e-4)
