"""Summarize warm steps for the four consecutive EP=4 runs."""

import os
import csv
import json
import statistics as st
from pathlib import Path

root = Path(__file__).parent
runs = []
fingerprints = {}
reverse = os.getenv("REVERSE") == "1"
folder = "reverse" if reverse else "paired"
names = (
    ["1_fused", "0_hot", "3_hot", "2_fused"]
    if reverse
    else ["0_fused", "1_hot", "2_hot", "3_fused"]
)
for name in names:
    ranks = []
    for r in range(4):
        rows = [
            json.loads(line)
            for line in (root / folder / name / f"rank{r}.jsonl")
            .read_text()
            .splitlines()
        ]
        assert [v["step"] for v in rows] == list(range(81))
        pair = rows[0]["data"], rows[0]["init"]
        assert fingerprints.setdefault(r, pair) == pair
        assert rows[-1]["placements"] == 0
        ranks.append(rows)
    runs.append(
        [max(g["seconds"] for g in group) * 1000 for group in list(zip(*ranks))[1:]]
    )
with (root / (folder + ".csv")).open("w") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["step", "off_1_ms", "on_1_ms", "on_2_ms", "off_2_ms"])
    for i, vals in enumerate(zip(*runs), 1):
        writer.writerow([i, *vals])
for fn in (st.mean, st.median):
    print(fn.__name__, [round(fn(v[20:]), 3) for v in runs])
    a, b = fn(runs[0][20:] + runs[3][20:]), fn(runs[1][20:] + runs[2][20:])
    print(a, b, (b / a - 1) * 100)
