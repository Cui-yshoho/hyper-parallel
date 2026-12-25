"""Retain references to HMC host counters only; no device copies on the hot path."""

import atexit
import json
import os
from pathlib import Path

from hyper_multicore.modules.mega_moe.hot_replica.bf16.resources import (
    PlacementResources,
)

original = PlacementResources.__init__
counters = []


def init(self, *args, **kwargs):
    original(self, *args, **kwargs)
    counters.append(self.statistics)


PlacementResources.__init__ = init


@atexit.register
def dump():
    (
        Path(os.environ["PERFORMANCE_OUTPUT"]) / f"planner_{os.environ['RANK']}.json"
    ).write_text(json.dumps(counters))
