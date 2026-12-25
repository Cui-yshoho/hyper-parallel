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
fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
fig.subplots_adjust(left=0.048, right=0.99, top=0.81, bottom=0.15, wspace=0.2)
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
for mode, label, color, style in [
    ("native", "Native", "#244d75", "-"),
    ("fused", "MegaMoE + MegaGate + MegaMHC", "#d65b23", "--"),
]:
    with (root / f"{mode}.csv").open() as f:
        rows = list(csv.DictReader(f))
    for ax, key, title in zip(
        axes, ("loss", "norm", "val"), ("Training Loss", "Grad Norm", "Validation Loss")
    ):
        points = [(int(r["step"]), float(r[key])) for r in rows if r[key]]
        x, y = zip(*points)
        assert list(x) == list(range(0, 201, 20) if key == "val" else range(1, 201))
        ax.plot(
            x,
            y,
            style,
            color=color,
            label=label,
            linewidth=1.45 if key != "val" else 2,
            marker="o" if key == "val" else None,
            markersize=5 if mode == "native" else 3,
        )
        ax.set(xlabel="Step", xticks=range(0, 201, 50), xlim=(-3, 203))
        ax.set_title(title, loc="left", fontweight="bold", color="#173656", pad=10)
        ax.grid(axis="y", color="#dbe4e9")
        ax.spines[["top", "right"]].set_visible(False)
fig.legend(
    *axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False
)
fig.savefig(root / "toy.png", dpi=180)
print(json.dumps(results, indent=2))
