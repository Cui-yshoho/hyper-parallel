"""Check paired runs and render training metrics and absolute differences."""

import csv
import json
import math
import statistics as st
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent / "benchmark"))
from precision import plot_toy

init = {}
results = {}
for mode in ("native", "fused", "hot"):
    ranks = []
    for r in range(4):
        rows = [
            json.loads(line)
            for line in (root / mode / f"rank{r}.jsonl").read_text().splitlines()
        ]
        assert [row["step"] for row in rows] == list(range(201))
        pair = rows[0]["data"], rows[0]["init"]
        assert init.setdefault(r, pair) == pair
        ranks.append(rows)
    summary = []
    for step, group in enumerate(zip(*ranks)):
        for k in ("loss", "norm", "val"):
            vals = [x.get(k) for x in group]
            assert len(set(vals)) == 1 and (vals[0] is None or math.isfinite(vals[0]))
        row = {
            k: group[0].get(k)
            for k in ("step", "loss", "norm", "val", "placements", "calls")
        }
        row["seconds"] = max(x.get("seconds", 0) for x in group)
        summary.append(row)
    with (root / f"{mode}.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(summary)
    results[mode] = dict(
        first20=st.mean(x["loss"] for x in summary[1:21]),
        last20=st.mean(x["loss"] for x in summary[-20:]),
        initial=summary[0]["val"],
        final=summary[-1]["val"],
        grad=st.mean(x["norm"] for x in summary[-20:]),
        seconds=st.mean(x["seconds"] for x in summary[21:]),
        placements=[a[-1]["placements"] for a in ranks],
        calls=[a[-1]["calls"] for a in ranks],
    )
assert len({v[0] for v in init.values()}) == 4
plot_toy(root)
print(json.dumps(results, indent=2))
