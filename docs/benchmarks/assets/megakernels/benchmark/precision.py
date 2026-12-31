"""Render paired, unsmoothed training metrics and their per-step errors."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator


def render(path, title, subtitle, labels, base, other, errors):
    steps = np.arange(1, 201)
    navy, muted, teal = "#173656", "#506781", "#007c70"
    for values in (base, other, errors):
        assert values.shape == (200, 2) and np.isfinite(values).all()
    assert (errors >= 0).all()
    fig, axes = plt.subplots(
        2, 2, figsize=(12, 6.6), sharex="col", gridspec_kw={"height_ratios": [2, 1]}
    )
    fig.subplots_adjust(left=0.079, right=0.975, top=0.766, bottom=0.105, wspace=0.20, hspace=0.32)
    fig.text(0.04, 0.915, title, size=18, weight="bold", color=navy)
    fig.text(0.04, 0.855, subtitle, size=11, color=muted)
    for j, name in enumerate(("Loss", "Grad Norm")):
        top, bottom = axes[:, j]
        top.plot(steps, base[:, j], color=navy, lw=1.55, label=labels[0])
        top.plot(steps, other[:, j], "--", color="#df7120", lw=1.45, label=labels[1])
        if j == 1:
            top.set_yscale("log")
            low, high = top.get_ylim()
            ticks = [v for v in (0.2, 0.5, 1, 2, 5, 10, 20, 50) if low <= v <= high]
            top.set_yticks(ticks, labels=[str(v) for v in ticks])
            top.minorticks_off()
        top.set_title(name + (" · log scale" if j else ""), loc="left", weight="bold", color=navy)
        bottom.set_title(name + " Diff · absolute", loc="left", weight="bold", color=teal)
        bottom.plot(steps, errors[:, j], color=teal, lw=1.4)
        bottom.fill_between(steps, errors[:, j], alpha=0.10, color=teal)
        bottom.set_ylim(0, max(errors[:, j]) * 1.1 or 1)
        bottom.yaxis.set_major_locator(MaxNLocator(nbins=4))
        bottom.set_xlabel("Training step", color=muted)
        for ax in (top, bottom):
            ax.set_xlim(1, 200)
            ax.set_xticks([1, 40, 80, 120, 160, 200])
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dbe4e9", lw=0.7)
            ax.spines[:].set_visible(False)
            ax.tick_params(which="both", length=0, colors=muted, pad=5)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), frameon=False,
               loc="upper right", bbox_to_anchor=(0.985, 0.895), ncol=2)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def read_metrics(path, fields):
    with path.open() as stream:
        rows = [row for row in csv.DictReader(stream) if int(row["step"]) > 0]
    assert [int(row["step"]) for row in rows] == list(range(1, 201))
    return np.array([[float(row[key]) for key in fields] for row in rows])


def plot_toy(folder):
    native, fused = [read_metrics(folder / f"{mode}.csv", ("loss", "norm"))
                     for mode in ("native", "fused")]
    render(folder / "toy.png", "DeepSeek-V4.1  /  Two-layer training",
           "4 Ascend A3 ranks    ·    EP4    ·    200 steps",
           ("Native", "MegaMoE + MegaGate + MegaMHC"),
           native, fused, np.abs(native - fused))


def plot_qwen(folder):
    path = folder / "precision/hyper_fsdp2/steps.csv"
    # The maximum rank error cannot be inferred from the two rank means.
    series = [read_metrics(path, (prefix + "loss", prefix + "grad_norm"))
              for prefix in ("base_", "hot_", "max_rank_abs_")]
    render(folder / "precision.png", "Qwen3.5-35B-A3B  /  HotReplica under expert skew",
           "Hyper FSDP    ·    16 Ascend A3 ranks    ·    EP4    ·    200 steps",
           ("MegaMoE", "MegaMoE + HotReplica"), *series)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    plot_toy(root / "toy")
    plot_qwen(root / "results")
