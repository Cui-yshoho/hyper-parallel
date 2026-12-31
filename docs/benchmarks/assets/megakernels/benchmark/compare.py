"""Validate pairs across all ranks before computing aggregate metrics."""

import csv
import json
import math
import statistics as st
import sys
from pathlib import Path

root = Path(__file__).resolve().parent / "results"
mode = sys.argv[1] if len(sys.argv) > 1 else "perf"
fsdp = sys.argv[2] if len(sys.argv) > 2 else "hyper_fsdp2"
path = root / mode / fsdp
N = 200 if mode == "precision" else 20


def read(folder):
    assert (folder / "success").exists(), folder
    tables = []
    for r in range(16):
        rows = list(csv.DictReader((folder / f"metrics_rank{r}.csv").open()))
        assert len(rows) == N
        for i, a in enumerate(rows, 1):
            assert (int(a["step"]), int(a["rank"])) == (i, r)
            assert all(
                math.isfinite(float(a[k]))
                for k in ("loss", "grad_norm", "interval_seconds", "lr")
            )
            assert (
                json.loads(a["input_lengths"]) == [8192]
                and len(a["input_sha256"]) == 64
            )
            if mode == "precision":
                assert len(a["full_input_sha256"]) == 64
        tables.append(rows)
    return list(zip(*tables, strict=True))


A, B = map(read, (path / "base", path / "hot"))
rows = []
for step, (left, right) in enumerate(zip(A, B, strict=True), 1):
    rec = dict(step=step)
    for a, b in zip(left, right, strict=True):
        for k in ("input_lengths", "input_sha256", "full_input_sha256", "lr"):
            assert a[k] == b[k], (step, a["rank"], k)
    for label, side in [("base", left), ("hot", right)]:
        for k in ("loss", "grad_norm", "interval_seconds", "peak_allocated_gib"):
            rec[label + "_" + k] = (st.mean if k in ("loss", "grad_norm") else max)(
                float(x[k]) for x in side
            )
    for k in ("loss", "grad_norm"):
        rec["max_rank_abs_" + k] = max(
            abs(float(x[k]) - float(y[k])) for x, y in zip(left, right)
        )
    for k in ("invocations", "placements"):
        counts = [int(x[k]) for x in right]
        assert all(int(x[k]) == 0 for x in left)
        for func in (min, max):
            rec["hot_" + k + "_" + func.__name__] = func(counts)
    for rank, current in enumerate(right):
        before = int(B[step - 2][rank]["placements"]) if step > 1 else 0
        assert int(current["placements"]) > before, (step, rank)
    rows.append(rec)
with (path / "steps.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
summary = {
    "paired": 16 * N,
    "unique_inputs": len({x["input_sha256"] for step in A for x in step}),
}
for label in ("base", "hot"):
    times = [x[label + "_interval_seconds"] for x in rows[10:]]
    summary[label] = dict(
        mean_s=st.mean(times),
        median_s=st.median(times),
        peak_gib=max(x[label + "_peak_allocated_gib"] for x in rows),
        **{k: st.mean(x[label + "_" + k] for x in rows) for k in ("loss", "grad_norm")},
    )
summary["delta_pct"] = 100 * (summary["hot"]["mean_s"] / summary["base"]["mean_s"] - 1)
for k in ("loss", "grad_norm"):
    summary["max_rank_abs_" + k] = max(r["max_rank_abs_" + k] for r in rows)
    summary["step_mae_" + k] = st.mean(
        abs(r["base_" + k] - r["hot_" + k]) for r in rows
    )
counts = []
for rank in range(16):
    counters = json.loads((path / "hot" / f"planner_{rank}.json").read_text())
    counts.append(
        {
            k: sum(c.get(k, 0) for c in counters)
            for k in (
                "invocations",
                "placements",
                "placement_candidates",
                "bf16_band_bindings",
                "route_replay_misses",
                "protocol_rejections",
                "heap_rejections",
                "route_replays",
            )
        }
    )
    for k in ("invocations", "placements"):
        assert counts[-1][k] == int(B[-1][rank][k]), (rank, k)
    assert 0 < counts[-1]["placements"] <= counts[-1]["invocations"]
    assert counts[-1]["bf16_band_bindings"] == counts[-1]["placements"]
summary["planner_range"] = {
    k: [min(x[k] for x in counts), max(x[k] for x in counts)] for k in counts[0]
}
(path / "summary.json").write_text(json.dumps(summary, indent=2))
print(summary)
