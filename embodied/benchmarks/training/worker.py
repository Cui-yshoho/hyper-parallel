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

"""Isolated worker for one fresh benchmark repeat."""

import hashlib
import json
import sys
from pathlib import Path


def inventory(model, diagnostic):
    """Bind repeats to local assets. Hash the contents only outside timed runs."""
    import os

    root = Path(os.environ["ASSET_ROOT"]).resolve()
    weights = root / "hf_weights"
    locations = {
        "pi05": ["pi05_libero_base", "pi05-paligemma-tokenizer"],
        "groot_n17": ["GR00T-N1.7-3B", "Cosmos-Reason2-2B-processor"],
        "cosmos3_edge": ["Cosmos3-Edge"],
        "openwam_alpha": ["OpenWAM-Alpha-Pretrain-Foundation-Model"],
        "fastwam": ["fastwam", "Wan2.2-TI2V-5B"],
    }
    folders = [weights / name for name in locations[model]]
    if model == "pi05":
        folders.append(Path(os.environ["LEROBOT_PI05_PATH"]).resolve())
    data = "OpenWAM-LIBERO" if model in ("openwam_alpha", "cosmos3_edge") else "LIBERO_LeRobot_v3/libero_spatial"
    meta = root / "data" / data / "meta"
    files = {p for folder in folders for p in folder.rglob("*")
             if p.is_file() and p.suffix in (".safetensors", ".pt", ".pth", ".bin", ".json", ".yaml", ".model")}
    files.update(p for p in meta.glob("*") if p.suffix in (".json", ".npy"))
    manifest = {}
    for path in sorted(files):
        stat = path.stat()
        item = dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns)
        if diagnostic:
            checksum = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(4 << 20), b""):
                    checksum.update(block)
            item["sha256"] = checksum.hexdigest()
        manifest[str(path)] = item
    return manifest


def check_native(plan, output):
    """Surface unsupported sampling APIs separately from numerical disagreement."""
    expected = 2 if plan["model"] in ("openwam_alpha", "fastwam", "cosmos3_edge") else 1
    with (output / "trace-0.jsonl").open() as trace:
        for line in trace:
            row = json.loads(line)
            draws = row["rng"]["draws"]
            if any(len(draws[k]) < expected for k in ("noise", "time")):
                return "Missing noise or timestep observations"
            if not row["work"] or min(row["work"].values()) <= 0:
                return "Insufficient supervision evidence"
    return None


def main() -> None:
    """Import only the selected implementation in its own Python environment."""
    import torch
    from .continuity import deterministic_mode

    plan_path, name, directory, *flags = sys.argv[1:]
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    output = Path(directory)
    deterministic = deterministic_mode(plan, None)
    if deterministic:
        torch.use_deterministic_algorithms(True)
    if name == "lerobot":
        from .adapters.lerobot import run
    elif name in ("openwam", "fastwam"):
        from .adapters.wan_native import run
    else:
        from .adapters.world import run
    if flags not in ([], ["--trajectory"], ["--diagnostic"], ["--spatial"]):
        raise ValueError("Unexpected worker arguments")
    trajectory = flags == ["--trajectory"]
    diagnostic = flags == ["--diagnostic"] or trajectory
    native = plan["implementations"][0] in ("lerobot", "openwam", "fastwam")
    if native:
        assets = inventory(plan["model"], diagnostic)
    if trajectory or flags == ["--spatial"]:
        if not native or plan["hardware"]["devices"] != 1:
            raise ValueError("Trajectories require two native single-device runs")
        if not diagnostic and (plan["hardware"]["device"] != "npu" or plan["batch"]["global"] != 1
                               or plan["model"] not in ("groot_n17", "pi05", "openwam_alpha", "fastwam", "cosmos3_edge")):
            raise ValueError("Expected a single-device Spatial timing plan")
        result = run(plan, name, output, diagnostic=diagnostic, trajectory=True)
        if not diagnostic:
            schedule = (output / "schedule.json").read_bytes()
            result["effective_config"]["spatial_schedule_sha256"] = hashlib.sha256(schedule).hexdigest()
    else:
        result = run(plan, name, output, diagnostic=True) if diagnostic else run(plan, name, output)
    if deterministic:
        if not torch.are_deterministic_algorithms_enabled():
            raise RuntimeError("Deterministic algorithms disabled during the WAM benchmark")
        result["environment"]["deterministic"] = True
    if native:
        result["effective_config"]["lr_mode"] = plan.get("lr_mode", "controlled")
        result["inventory"] = assets
        if diagnostic:
            result["insufficient"] = check_native(plan, output)
    rank = result["record"]["rank"]
    with (output / f"rank-{rank}.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, allow_nan=False)


if __name__ == "__main__":
    main()
