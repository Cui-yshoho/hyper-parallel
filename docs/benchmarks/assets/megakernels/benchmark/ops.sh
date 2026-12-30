#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results
export PERFORMANCE_OUTPUT="$PWD/results"
CARDS=0 CANN_COMPARE=0 bash run.sh "$PWD/v41.py"
CARDS=0,1,2,3 bash run.sh -m torch.distributed.run --standalone --nproc-per-node=4 "$PWD/experts.py"
CARDS=0,1 bash run.sh -m torch.distributed.run --standalone --nproc-per-node=2 "$PWD/stack.py"
CARDS=0 VEOMNI_RUN_HMC_NPU_TEST=1 bash run.sh -m pytest -q tests/seed_omni/modules/deepseek_v41/test_deepseek_v41_modules.py -k hyper_multicore
CARDS=0,1,2,3 VEOMNI_RUN_MEGAMOE_NPU_TEST=1 bash run.sh -m pytest -q tests/ops/moe_experts/test_hyper_megamoe.py
if [[ ${CANN_COMPARE:-0} == 1 ]]; then
    CARDS=0 CANN_COMPARE=1 bash run.sh "$PWD/v41.py"
    for ref in post norm cann; do
        CARDS=0,1 MHC_REFERENCE=$ref bash run.sh -m torch.distributed.run --standalone --nproc-per-node=2 "$PWD/stack.py"
    done
fi
