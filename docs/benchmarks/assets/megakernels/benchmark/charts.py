"""Render measured forward/backward latency and the paired 200-step training curves."""

import json
from pathlib import Path
import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from precision import plot_qwen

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
if (root / "precision/hyper_fsdp2/steps.csv").exists():
    plot_qwen(root)
