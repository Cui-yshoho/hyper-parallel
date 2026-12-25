"""Replay 16-rank Qwen3.5 expert histograms with the A3 EP=4 planner."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import median

from hyper_multicore.experimental import HotReplicaPlanner, PlacementRequest

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "directory",
    nargs="?",
    type=Path,
    help="Directory containing route_0.json through route_15.json",
)
parser.add_argument("--cores", type=int, default=24)
args = parser.parse_args()
if args.directory is None:
    with gzip.open(Path(__file__).with_name("routes.json.gz"), "rt") as stream:
        samples = json.load(stream)
else:
    samples = [
        json.loads((args.directory / f"route_{i}.json").read_text())["samples"]
        for i in range(16)
    ]
assert all(s.keys() == samples[0].keys() for s in samples)
planner = HotReplicaPlanner()
ratios = []
planned = 0
for key in samples[0]:
    for first in range(0, 16, 4):
        counts = tuple(tuple(s[key]) for s in samples[first : first + 4])
        assert all(len(c) == 256 and sum(c) == 8192 * 8 for c in counts)
        totals = list(map(sum, zip(*counts)))
        peak = max(sum(totals[i : i + 64]) for i in range(0, 256, 64))
        ratios.append(peak * 4 / sum(totals))
        req = PlacementRequest(
            counts_by_source=counts,
            maximum_received=peak,
            total_rows=sum(totals),
            rank=0,
            hidden_size=2048,
            intermediate_size=512,
            cube_cores=args.cores,
            training=True,
            rank_nodes=(0, 0, 0, 0),
        )
        planned += int(planner.plan(req) is not None)
print(
    json.dumps(
        dict(
            samples=len(ratios),
            cube_cores=args.cores,
            plans=planned,
            median_peak_over_mean=median(ratios),
            max_peak_over_mean=max(ratios),
        ),
        indent=2,
    )
)
