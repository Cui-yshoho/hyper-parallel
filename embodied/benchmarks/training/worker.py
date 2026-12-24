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

import json
import sys
from pathlib import Path


def main() -> None:
    """Import only the selected implementation in its own Python environment."""
    plan_path, name, directory, *flags = sys.argv[1:]
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    output = Path(directory)
    if name == "lerobot":
        from .adapters.lerobot import run
    elif name in ("openwam", "fastwam"):
        from .adapters.wan_native import run
    else:
        from .adapters.world import run
    result = run(plan, name, output, diagnostic=True) if flags == ["--diagnostic"] else run(plan, name, output)
    rank = result["record"]["rank"]
    with (output / f"rank-{rank}.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, allow_nan=False)


if __name__ == "__main__":
    main()
