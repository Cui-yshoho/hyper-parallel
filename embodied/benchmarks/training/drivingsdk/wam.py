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

"""Run the patched upstream WAM trainer on an existing single-card Spatial plan."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import torch.distributed as dist

from benchmarks.training import worker
from benchmarks.training.adapters import wan_native
from benchmarks.training.drivingsdk import COMMITS


def main() -> None:
    """Keep the older upstream configs and online text encoding compatible with the same benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    backend = plan["implementations"][0]
    if backend not in ("openwam", "fastwam") or plan["hardware"] != {"device": "npu", "devices": 1}:
        parser.error("Expected a single-NPU native WAM plan")
    root = Path(os.environ[f"{backend.upper()}_ROOT"]).resolve()
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip() != COMMITS[backend]:
        parser.error("Incorrect WAM revision")
    out = args.output.resolve()
    out.mkdir(parents=True)
    path = out / "plan.json"
    path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    argv = [__file__, str(path), backend, str(out), "--spatial"]
    with patch.object(sys, "argv", argv):
        if backend == "openwam":
            command = wan_native.command

            def _compatible(*params):
                checkout, flags = command(*params)
                flags.remove("training.speed_preset=null")
                return checkout, flags

            dist.init_process_group("gloo", rank=0, world_size=1, init_method=(out / "group").as_uri())
            try:
                with patch.object(wan_native, "command", _compatible):
                    worker.main()
            finally:
                if dist.is_initialized():
                    dist.destroy_process_group()
        else:
            # FastWAM is installed only in the FastWAM worker environment.
            from fastwam.models.wan22.fastwam import FastWAM

            if root not in Path(sys.modules[FastWAM.__module__].__file__).resolve().parents:
                raise ValueError("Set PYTHONPATH to the patched FastWAM src directory")
            build = FastWAM.build_inputs

            def _online(model, sample, *args, **kwargs):
                context, mask = model.encode_prompt(sample["prompt"])
                return build(model, dict(sample, context=context, context_mask=mask), *args, **kwargs)

            with patch.object(FastWAM, "build_inputs", _online):
                worker.main()


if __name__ == "__main__":
    main()
