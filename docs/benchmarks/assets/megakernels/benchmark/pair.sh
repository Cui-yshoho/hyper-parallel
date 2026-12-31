#!/bin/bash
set -eu
cd "$(dirname "$0")"
mode=${1:-precision}
fsdp=${2:-hyper_fsdp2}
for variant in hot base; do
    if test -f "results/$mode/$fsdp/$variant/success"; then continue; fi
    until [[ $(npu-smi info |grep -c 'No running processes') = 8 ]]; do sleep 8; done
    date; echo "start $variant"
    bash train.sh "$variant" "$mode" "$fsdp"
    if [[ $variant == hot ]]; then
        python - "results/$mode/$fsdp/hot" <<'CHECK'
import json
import sys
from pathlib import Path

for rank in range(16):
    counters = json.loads((Path(sys.argv[1]) / f"planner_{rank}.json").read_text())
    assert sum(c["placements"] for c in counters) > 0, rank
CHECK
    fi
    date; echo "complete $variant"
done
python compare.py "$mode" "$fsdp"
