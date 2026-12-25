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

"""Episode-level LIBERO split shared by independent GR00T readers."""


def partition(episodes: list, length: int) -> tuple[list, list]:
    """Reserve the last whole demonstration per task and sample four evaluation frames per task."""
    spans = []
    last = {}
    cursor = 0
    for row in episodes:
        start, stop = int(row["dataset_from_index"]), int(row["dataset_to_index"])
        tasks = row["tasks"]
        if start != cursor or stop <= start or len(tasks) != 1:
            raise ValueError("Expected contiguous single-task episodes")
        spans.append((start, stop, int(row["episode_index"]), tasks[0]))
        last[tasks[0]] = start
        cursor = stop
    if cursor != length or len({s[2] for s in spans}) != len(spans):
        raise ValueError("Invalid episode index")
    train, validation = [], []
    covered = set()
    for start, stop, episode, task in spans:
        if start == last[task]:
            if stop - start < 4:
                raise ValueError("Validation episode too short")
            validation.extend((start + i * (stop - start) // 4, episode) for i in range(4))
        else:
            train.extend(range(start, stop))
            covered.add(task)
    if not train or covered != last.keys():
        raise ValueError("Need training and validation episodes for each task")
    return train, validation
