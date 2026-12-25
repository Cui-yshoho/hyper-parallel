#!/bin/bash
set -eu
cd "$(dirname "$0")"
mode=${1:-precision}
fsdp=${2:-hyper_fsdp2}
for variant in base hot; do
    if test -f "results/$mode/$fsdp/$variant/success"; then continue; fi
    until [[ $(npu-smi info |grep -c 'No running processes') = 8 ]]; do sleep 8; done
    date; echo "start $variant"
    bash train.sh "$variant" "$mode" "$fsdp"
    date; echo "complete $variant"
done
python compare.py "$mode" "$fsdp"
