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

"""Prepare independent video QA and video generation inputs from the VideoPhy-2 training archive."""

import argparse
import csv
import json
from pathlib import Path
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile


def prepare(source: Path, output: Path, limit: int, archive_order: bool) -> None:
    """Join media by relative URL and preserve the original one-based CSV row IDs."""
    if limit < 1:
        raise ValueError("Expected a positive number of videos")
    # NVIDIA Cosmos Framework b52271d8 physical commonsense template (LICENSE.Cosmos).
    prompt = Path(__file__).with_name("videophy2_pc.txt").read_text(encoding="utf-8")
    with (source / "videophy2_training.csv").open(encoding="utf-8", newline="") as file:
        rows = {"videophy2_train" + unquote(urlsplit(row["video_url"]).path): (i, row)
                for i, row in enumerate(csv.DictReader(file), 1)}
    with ZipFile(source / "videophy2_train.zip") as videos:
        names = videos.namelist()
        members = set(names)
        keys = [k for k in (names if archive_order else rows) if k in rows and k in members]
        if len(keys) < limit:
            raise ValueError(f"Only {len(keys)} matching videos")
        output.mkdir(parents=True, exist_ok=False)
        (output / "text").mkdir()
        (output / "media").mkdir()
        dialogs, captions = [], []
        for key in keys[:limit]:
            i, row = rows[key]
            uid = f"conversation_{i:04d}"
            video = f"media/video_{i:04d}.mp4"
            text = f"text/{uid}.json"
            score = row["pc"].strip()
            if score not in {"1", "2", "3", "4", "5"} or not row["caption"].strip():
                raise ValueError(f"Missing supervision for {uid}")
            dialog = {"conversations": [
                {"role": "user", "content": [{"type": "video", "video": "video_0"}, {"type": "text", "text": prompt}]},
                {"role": "assistant", "content": [{"type": "text", "text": score}]},
            ]}
            (output / video).write_bytes(videos.read(key))
            (output / text).write_text(json.dumps(dialog), encoding="utf-8")
            dialogs.append(dict(id=uid, media=video, conversation=text))
            captions.append(json.dumps(dict(video=video, caption=row["caption"])))
    (output / "meta.json").write_text(json.dumps(dialogs, indent=2), encoding="utf-8")
    (output / "metadata.jsonl").write_text("\n".join(captions) + "\n", encoding="utf-8")


def main() -> None:
    """Create a new directory with both task manifests and shared video files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory with training CSV and ZIP")
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--archive-order", action="store_true", help="Reproduce the 16-video smoke test")
    args = parser.parse_args()
    prepare(args.source, args.output, args.limit, args.archive_order)


if __name__ == "__main__":
    main()
