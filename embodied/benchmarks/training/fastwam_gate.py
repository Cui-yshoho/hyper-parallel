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

"""Fast-WAM public optimization exercise. Never use this verdict for the strict benchmark."""

import math
from decimal import Decimal

LIMITS = {"loss": 0.02, "loss_video": 0.02, "loss_action": 0.02, "pre_clip_norm": 0.15}


def check_metrics(reference, candidate):
    """Compare decimal log values with strict thresholds, including the exact boundary."""
    results = {}
    for key, limit in LIMITS.items():
        a, b = reference[key], candidate[key]
        if any(type(v) not in (float, int) or not math.isfinite(v) or v < 0 for v in (a, b)):
            raise ValueError(f"Invalid {key}")
        ref = Decimal(str(a))
        diff = abs(Decimal(str(b)) - ref)
        error = float(diff / ref) if ref else None
        results[key] = dict(reference=a, candidate=b,
                            relative_error=error if error is not None and math.isfinite(error) else None,
                            limit=limit, passed=diff < Decimal(str(limit)) * ref if ref else not diff)
    return results


def _structure(value, key=""):
    """Allow floating encoder variation while preserving masks, shapes and discrete inputs."""
    if isinstance(value, dict):
        if "shape" in value and str(value.get("dtype", "")).startswith(("torch.float", "torch.bfloat")):
            if "mask" not in key and "pad" not in key:
                return value["shape"], value["dtype"]
        return {k: _structure(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [_structure(v, key) for v in value]
    return value


def check_update(step, left, right, report):
    """Called after the shared evidence, finite-value and zero-rate checks."""
    def reject(reason):
        report["differences"].append(dict(step=step, reason=reason))

    for key in ("sources", "work", "rng", "parameters"):
        if left[key] != right[key]:
            reject(f"{key} differs")
    if set(left["work"]) != {"valid_frames", "valid_action_steps"}:
        reject("Incomplete Fast-WAM supervision")
    if not left["inputs"].get("prompt") or left["inputs"]["prompt"] != right["inputs"].get("prompt"):
        reject("Missing or different text prompt")
    if left["inputs"]["sample"] != right["inputs"]["sample"]:
        reject("Raw Fast-WAM sample differs")
    if _structure(left["inputs"]["encoded"]) != _structure(right["inputs"]["encoded"]):
        reject("Encoder layout or mask differs")
    for key in ("lr", "rates"):
        if left["probes"][key] != right["probes"][key]:
            reject(f"{key} differs")
    for key in ("before", "grad", "after", "delta", "exp_avg", "exp_avg_sq"):
        if _structure(left["probes"][key]) != _structure(right["probes"][key]):
            reject(f"{key} probe layout differs")
    if step == 1 and left["probes"]["before"] != right["probes"]["before"]:
        reject("Initial parameter sample differs")
    checks = check_metrics(*(dict(row["metrics"], pre_clip_norm=row["pre_clip_norm"]) for row in (left, right)))
    report["observations"][-1]["checks"] = checks
    for key, result in checks.items():
        if not result["passed"]:
            reject(f"{key} outside tolerance: {result}")
