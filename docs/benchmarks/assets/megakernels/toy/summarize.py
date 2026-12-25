"""Check paired runs and render the train and validation metrics."""

import csv
import json
import math
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).parent
init = {}
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
results = {}
for mode, label, color, style in [
    ("native", "Native", "#143856", "-"),
    ("fused", "Fused", "#008879", "--"),
    ("hot", "Fused + HotReplica", "#bf5706", ":"),
]:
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
    for ax, k, title in zip(
        axes,
        ["loss", "val", "norm"],
        [
            "Training loss (10-step mean)",
            "Validation loss",
            "Gradient norm (10-step mean)",
        ],
    ):
        if k == "val":
            x = list(range(0, 201, 20))
            y = [summary[i][k] for i in x]
        else:
            x = list(range(10, 201, 10))
            y = [st.mean(v[k] for v in summary[i - 9 : i + 1]) for i in x]
        ax.plot(
            x,
            y,
            style,
            color=color,
            label=label,
            linewidth=2,
            marker="o" if k == "val" else None,
            markersize=3,
        )
        ax.set(title=title, xlabel="Step")
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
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
axes[0].legend(frameon=False)
fig.savefig(root / "toy.png", dpi=180)
print(json.dumps(results, indent=2))
