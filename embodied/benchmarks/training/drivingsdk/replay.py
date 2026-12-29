# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

"""Measure a patched model against the exact input files from a verified official replay."""

import argparse
import hashlib
import math
from contextlib import ExitStack
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import torch

from benchmarks.training.capture import fingerprint
from benchmarks.training.drivingsdk import COMMITS
from benchmarks.training.metrics import measure_rank
from benchmarks.training.official import _seed, _snapshot
from benchmarks.training.official_evidence import verified_capture
from benchmarks.training.official_perf import _upstream
from benchmarks.training.policy_convergence import _write
from benchmarks.training.trajectory import _probe


def main() -> None:
    """Record deviations without labeling the patched model as an aligned official implementation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    # Install Ascend compatibility hooks before loading either upstream model.
    import_module("torch_npu.contrib.transfer_to_npu")
    root, out = args.capture.resolve(), args.output.resolve()
    gate, plan, rows = verified_capture(root)
    pi = gate["upstream"] == "openpi"
    commit = COMMITS[gate["upstream"]]
    out.mkdir(parents=True)
    paths = [root / "batches" / f"{i + 1}.pt" for i in range(len(rows))]
    inputs = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
    batches = [torch.load(path, weights_only=True, map_location="cpu") for path in paths]
    torch.npu.set_device(0)
    with ExitStack() as stack:
        if not pi:
            # The optional Isaac patcher must run before importing the backbone.
            from mx_driving.patcher import Patcher, QWen3VLNPU

            Patcher().add(QWen3VLNPU).apply()
            from gr00t.model.modules.qwen3_backbone import Qwen3Backbone

            # This pinned release predates the CUDA layout hook expected by the Isaac adapter.
            stack.enter_context(
                patch.object(Qwen3Backbone, "_apply_vision_patch_embed_channels_last", lambda self: None, create=True)
            )
            torch.distributed.init_process_group("hccl", init_method=(out / "hccl").as_uri(), rank=0, world_size=1)
            stack.callback(torch.distributed.destroy_process_group)
        _seed(plan["seed"])
        step, named, opt = _upstream(root, stack, pi, batches, rows, commit)
        _snapshot(root, out, named, pi, "initial.json")
        params = [p for _, p in sorted(named.items()) if p.requires_grad]
        losses = []

        def _update():
            index = len(losses)
            _seed(plan["seed"] + index)
            loss = step(index)
            if not math.isfinite(loss):
                raise ValueError(f"Non-finite loss at step {index + 1}")
            losses.append(loss)
            return 1

        api = torch.npu
        record = measure_rank(
            plan,
            0,
            _update,
            api.synchronize,
            lambda: None,
            api.reset_peak_memory_stats,
            lambda: (api.max_memory_allocated(), api.max_memory_reserved()),
        )
        if any(int(opt.state[p]["step"]) != len(rows) for p in params):
            raise ValueError("Incomplete optimizer updates")
        fields = {"after": params, "grad": [p.grad for p in params]}
        for key in ("exp_avg", "exp_avg_sq"):
            fields[key] = [opt.state[p][key] for p in params]
        probes = {key: fingerprint(_probe(values, len(rows) - 1)) for key, values in fields.items()}
        _write(
            out / "result.json",
            {"record": record, "inputs": inputs, "plan": plan, "commit": commit, "probes": probes, "losses": losses},
        )


if __name__ == "__main__":
    main()
