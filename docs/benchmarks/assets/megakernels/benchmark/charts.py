"""Render measured forward/backward latency and the paired 200-step training curves."""

import csv
import json
from pathlib import Path
import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

root = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
teal = "#007c70"
navy = "#173656"
muted = "#506781"
grid = "#dbe4e9"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.axisbelow": True,
        "xtick.color": muted,
        "ytick.color": muted,
        "axes.labelcolor": muted,
        "axes.titlecolor": navy,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)
groups = [
    ("MegaGate · text", "gate_text_8192"),
    ("MegaGate · mixed", "gate_mixed_8192"),
    ("MegaMHC · FFN boundary", "mhc_8192"),
    ("MegaMoE + Clamped SwiGLU", "clamp"),
    ("HotReplica · skew test", "skew"),
]
if (root / "mhc_cann_8192.json").exists():
    groups.insert(3, ("MegaMHC · vs CANN", "mhc_cann_8192"))
fig, ax = plt.subplots(figsize=(11.5, 4.5))
fig.subplots_adjust(left=0.27, right=0.95, top=0.78, bottom=0.12)
fig.text(
    0.04,
    0.9,
    "Ascend A3  /  Forward + backward latency",
    size=18,
    color=navy,
    weight="bold",
)
fig.text(
    0.04,
    0.835,
    "Median of six rounds    ·    8,192 tokens per rank    ·    each baseline = 100%",
    size=11,
    color=muted,
)
for idx, (name, key) in enumerate(groups):
    values = json.loads((root / (key + ".json")).read_text())["median_ms"]
    a, b = values["base"], values["fused"]
    v = b / a * 100
    ax.barh(idx, 100, color="#e8eff2", height=0.52)
    ax.barh(idx, v, color=teal, height=0.52)
    ax.text(
        v - 1.6,
        idx,
        f"{v - 100:+.1f}%",
        ha="right",
        color="white",
        weight="bold",
        va="center",
    )
    ax.text(103, idx, f"{a:.2f} → {b:.2f} ms", va="center", color=navy)
ax.set_yticks(range(len(groups)), [a for a, _ in groups], color=navy, fontsize=11)
ax.set_xlim(0, 140)
ax.set_xticks([0, 25, 50, 75, 100], ["0", "25%", "50%", "75%", "100%"])
ax.invert_yaxis()
ax.grid(axis="x", color=grid, linewidth=0.7)
fig.savefig(root / "operators.png", dpi=180)
plt.close(fig)
p = root / "precision/hyper_fsdp2/steps.csv"
if p.exists():
    rows = list(csv.DictReader(p.open()))
    assert [int(x["step"]) for x in rows] == list(range(1, 201))
    t = np.arange(1, 201)
    fig, axs = plt.subplots(
        2, 2, figsize=(12, 5.9), gridspec_kw={"height_ratios": [3, 1]}
    )
    fig.subplots_adjust(
        top=0.77, bottom=0.13, left=0.08, right=0.97, wspace=0.2, hspace=0.25
    )
    fig.text(
        0.045,
        0.915,
        "Qwen3.5-35B-A3B  /  HotReplica under expert skew",
        size=18,
        weight="bold",
        color=navy,
    )
    fig.text(
        0.045,
        0.858,
        "Hyper FSDP    ·    16 Ascend A3 ranks    ·    EP4    ·    Top-8 of 64 experts    ·    200 steps",
        size=11,
        color=muted,
    )
    for j, (k, title) in enumerate([("loss", "Loss"), ("grad_norm", "Grad Norm")]):
        ax = axs[0, j]
        diff = axs[1, j]
        for label, col, style, legend in [
            ("base", navy, "-", "MegaMoE"),
            ("hot", "#e78131", "--", "MegaMoE + HotReplica"),
        ]:
            a = [float(x[label + "_" + k]) for x in rows]
            ax.plot(t, a, style, color=col, lw=1.5, label=legend)
        ax.set_title(title, loc="left", weight="bold")
        if j == 1:
            ax.set_yscale("log")
            ax.set_title("Grad Norm · log scale", loc="left", weight="bold")
        ax.tick_params(labelbottom=False)
        d = [float(x["max_rank_abs_" + k]) for x in rows]
        diff.plot(t, d, color=teal)
        if max(d) == 0:
            diff.set_ylim(-0.1, 0.1)
            diff.set_yticks([0])
        diff.set_xlabel("Training step")
        diff.set_title(
            "Max absolute difference across ranks", loc="left", fontsize=9, color=muted
        )
        for a in [ax, diff]:
            a.set_xlim(1, 200)
            a.set_xticks([1, 40, 80, 120, 160, 200])
            a.grid(axis="y", color=grid, lw=0.65)
    fig.legend(
        *axs[0, 0].get_legend_handles_labels(),
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(0.985, 0.895),
        ncol=2,
    )
    fig.savefig(root / "precision.png", dpi=180)
    plt.close(fig)
