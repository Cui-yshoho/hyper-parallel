#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
base=${BENCH_DATA:?Set BENCH_DATA to the directory containing model, real_vlm and precision_vlm_3200}
variant=${1:?base or hot}
mode=${2:-perf}
fsdp=${3:-hyper_fsdp2}
impl=fused_hyper_megamoe
case $variant in hot) impl=fused_hyper_megamoe_hot_replica;; base) ;; *) exit 2;; esac
vit=false
if [[ $fsdp == hyper_fsdp2 ]]; then vit=true; fi
steps=20; data=real_vlm; det=false
unset HCCL_DETERMINISTIC NPU_DETERMINISTIC FULL_PRECISION_INPUT_HASH
case $mode in
 precision) steps=200; data=precision_vlm_3200; det=true; export HCCL_DETERMINISTIC=strict NPU_DETERMINISTIC=1 PYTHONHASHSEED=42 FULL_PRECISION_INPUT_HASH=1;;
 smoke) steps=2;;
 perf) ;;
 *) exit 2;;
esac
export PERFORMANCE_OUTPUT="$PWD/results/$mode/$fsdp/$variant"
mkdir -p "$(dirname "$PERFORMANCE_OUTPUT")"
mkdir "$PERFORMANCE_OUTPUT"
git -C "$VEOMNI_ROOT" rev-parse HEAD > "$PERFORMANCE_OUTPUT/base_sha"
git -C "$VEOMNI_ROOT" diff HEAD > "$PERFORMANCE_OUTPUT/change.patch"
bash run.sh -m torch.distributed.run --standalone --nproc-per-node=16 "$PWD/run_performance.py" "$PWD/config.yaml" \
  --model.model_path="$base/model" --data.train_path="$base/$data" \
  --model.accelerator.ep_size=4 --model.accelerator.extra_parallel_sizes=4 \
  --model.accelerator.fsdp_config.fsdp_mode="$fsdp" --model.accelerator.fsdp_config.expert_fsdp_shard_dim=1 \
  --model.accelerator.fsdp_config.hyper_parallel.comm_fusion_vit="$vit" \
  --model.ops_implementation.chunk_gated_delta_rule_implementation=fla_npu \
  --model.ops_implementation.moe_implementation="$impl" --train.max_steps="$steps" --train.enable_full_determinism="$det" \
  --train.checkpoint.output_dir="$PERFORMANCE_OUTPUT/checkpoint" > "$PERFORMANCE_OUTPUT/train.log" 2>&1
touch "$PERFORMANCE_OUTPUT/success"
