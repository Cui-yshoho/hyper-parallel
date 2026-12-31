"""Validate the numerical and structural claims made in the experiment report."""

from pathlib import Path
import csv, json, statistics, math

p = Path.cwd() / "results"


def read(path):
    return json.loads((p / path).read_text())


for mode, fsdp, n in [
    ("perf", "hyper_fsdp2", 20),
    ("perf", "fsdp2", 20),
    ("precision", "hyper_fsdp2", 200),
]:
    info = read(f"{mode}/{fsdp}/summary.json")
    assert info["paired"] == 16 * n and info["unique_inputs"] == 16 * n
    with (p / mode / fsdp / "steps.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == n
    for step, row in enumerate(rows, 1):
        assert int(row["step"]) == step
        for counter in ("invocations", "placements"):
            for bound in ("min", "max"):
                assert int(row[f"hot_{counter}_{bound}"]) == 80 * step
    for counter in ("invocations", "placements", "bf16_band_bindings"):
        assert info["planner_range"][counter] == [80 * n, 80 * n]
    for metric in ("loss", "grad_norm"):
        key = "max_rank_abs_" + metric
        errors = [float(row[key]) for row in rows]
        assert all(math.isfinite(x) and x >= 0 for x in errors)
        assert max(errors) == info[key]
        mae = statistics.mean(
            abs(float(row["base_" + metric]) - float(row["hot_" + metric]))
            for row in rows
        )
        assert math.isclose(mae, info["step_mae_" + metric])
    for variant in ("hot", "base"):
        duration = statistics.mean(
            float(row[variant + "_interval_seconds"]) for row in rows[10:]
        )
        assert math.isclose(duration, info[variant]["mean_s"])
    print(mode, fsdp, info["paired"], info["planner_range"]["placements"])
for key in ("gate_text_8192", "gate_mixed_8192", "mhc_8192", "clamp", "skew"):
    d = read(key + ".json")
    if key.startswith("gate"):
        assert d["mismatched_routes"] == 0
    if key == "skew":
        assert any(c["placements"] > 0 for c in d["counters"])
    es = (
        d["outputs"] + list(d["gradients"].values())
        if "outputs" in d
        else list(d["grad_and_output_errors"].values())
    )
    assert all(0 <= x < 0.03 for x in es)
    for k, v in d["times_ms"].items():
        assert (
            len(v) == 6
            and min(v) > 0
            and math.isfinite(max(v))
            and statistics.median(v) == d["median_ms"][k]
        )
    print(key, "max L2", max(es))
for r in range(2):
    d = read(f"ablation_{r}.json")
    assert all(v["count"] == 50 for v in d.values())
    assert d["no_mhc"]["output"] == 0 and d["fixed_mhc"]["changed_routes"] == [0, 0]
    print("rank", r, d["mhc"]["grad_l2"], d["fixed_mhc"]["grad_l2"])

if (p / "cann_ablation_0.json").exists():
    for r in range(2):
        for variant in ("cann", "post", "norm"):
            d = read(f"{variant}_ablation_{r}.json")["all"]
            if variant != "norm":
                assert d["changed_routes"] == [0, 0]
                assert max(d["output"], d["input_grad"], d["grad_l2"]) < 0.03
            print(variant, r, d["changed_routes"], d["grad_l2"])
