import glob
import hashlib
import io
import json
import os
import random
from pathlib import Path

import av
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
from tokenizers import Tokenizer

src = Path(os.environ["SOURCE_DATA"])
root = Path(os.environ["BENCH_DATA"])
out = root / "precision_vlm_3200"
out.mkdir(exist_ok=False)
rng = random.Random(42)
tok = Tokenizer.from_file(str(root / "model/tokenizer.json"))


def encode(v):
    return tok.encode(v.strip(), add_special_tokens=False).ids


def length(msg):
    return sum(
        5
        + len(
            encode(
                m["value"]
                .replace(
                    "<image>",
                    "<|vision_start|>" + "<|image_pad|>" * 4 + "<|vision_end|>",
                )
                .replace("<video>", video_str)
            )
        )
        for m in msg
    )


video_str = "".join(
    f"<{(i + 0.5) / 2:.1f} seconds><|vision_start|>"
    + "<|video_pad|>" * 4
    + "<|vision_end|>"
    for i in range(0, 20, 2)
)


def img(im):
    buf = io.BytesIO()
    im.convert("RGB").resize((64, 64), Image.Resampling.LANCZOS).save(buf, format="PNG")
    return buf.getvalue()


videos = []
for row in (src / "veomni_multimodal/llava_video_small/data.jsonl").open():
    a = json.loads(row)
    with av.open(a["videos"][0]) as c:
        frames = [img(frame.to_image()) for frame in c.decode(video=0)]
    video = [frames[round(i * (len(frames) - 1) / 19)] for i in range(20)]
    messages = a["conversations"]
    messages[0]["value"] = messages[0]["value"].replace("<image>", "<video>")
    assert sum(m["value"].count("<video>") for m in messages) == 1
    videos.append((messages, video))
    if len(videos) == 10:
        break
print("videos", len(videos), len(encode(video_str)), flush=True)
llava = json.load(open(src / "llava-en-zh-2k/llava_2k_local.json"))
rng.shuffle(llava)
pics = []
for a in llava:
    if len(a["images"]) != 1:
        continue
    msgs = [
        {
            "from": {"user": "human", "assistant": "gpt"}[m["role"]],
            "value": m["content"],
        }
        for m in a["messages"]
    ]
    if sum(m["value"].count("<image>") for m in msgs) != 1 or length(msgs) > 1800:
        continue
    pics.append((msgs, img(Image.open(a["images"][0]))))
    if len(pics) == 1800:
        break
print("pics", len(pics), len(set(x[1] for x in pics)), flush=True)
bins = {}
seen = set()
for f in sorted((src / "tulu-3-sft-mixture/data").glob("*.parquet")):
    selected = 0
    for batch in pq.ParquetFile(f).iter_batches(batch_size=1024, columns=["messages"]):
        for row in batch.to_pylist():
            msgs = row["messages"]
            if (
                not msgs
                or any(
                    m["role"] != ("user", "assistant")[i % 2]
                    or not m["content"].strip()
                    or any(
                        q in m["content"]
                        for q in ("<image>", "<video>", "<audio>", "<|")
                    )
                    for i, m in enumerate(msgs)
                )
                or len(msgs) % 2
            ):
                continue
            key = hashlib.sha256(str(msgs).encode()).digest()
            if key in seen:
                continue
            seen.add(key)
            m = [
                {
                    "from": "human" if t["role"] == "user" else "gpt",
                    "value": t["content"],
                }
                for t in msgs
            ]
            n = length(m)
            if n > 3500:
                continue
            bins.setdefault(n, []).append(m)
            selected += 1
            if selected >= 11000:
                break
        if selected >= 11000:
            break
    print(f.name, selected, flush=True)
for b in bins.values():
    rng.shuffle(b)
schema = pa.ipc.read_schema(
    pa.BufferReader(Path(__file__).with_name("schema.arrow").read_bytes())
)
rows = []
ns = []
pic_pool = []
while len(pic_pool) < 6400:
    rng.shuffle(pics)
    pic_pool.extend(pics)
for i in range(3200):
    (m1, p1), (m2, p2) = pic_pool[2 * i : 2 * i + 2]
    mv, v = videos[i % 10]
    m = m1 + m2 + mv
    left = 8192 - length(m)
    count = 0
    while left > 1400:
        pool = [k for k, b in bins.items() if b and 200 <= k <= left - 450]
        k = rng.choices(pool, weights=[len(bins[k]) for k in pool])[0]
        m += bins[k].pop()
        left -= k
        count += 1
    choices = [
        k
        for k, b in bins.items()
        if b and bins.get(left - k) and (2 * k != left or len(b) > 1)
    ]
    k = rng.choice(choices)
    m += bins[k].pop() + bins[left - k].pop()
    ns.append(count + 2)
    assert length(m) == 8192
    rows.append(
        dict(
            id=i,
            source="qwen_omni_offline_av",
            conversations=m,
            images=[p1, p2],
            videos=[v],
        )
    )
    if len(rows) == 100:
        pq.write_table(
            pa.Table.from_pylist(rows, schema=schema),
            out / f"train-{i // 100:02}.parquet",
        )
        rows = []
print("DONE", sum(ns), len(ns), flush=True)
