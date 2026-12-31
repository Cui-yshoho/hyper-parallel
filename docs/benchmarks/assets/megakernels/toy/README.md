# DeepSeek-V4.1 Toy 训练

在 [VeOmni eb6abe70](https://github.com/Cui-yshoho/VeOmni/tree/eb6abe706246b6a7ee61a4c222a098709d5e387a) 源码目录运行，包含测试目录。按[基准环境说明](../benchmark/README.md)激活 CANN、HyperMulticore 和 VeOmni，确认 Python 能导入 cann_ops_transformer。数据使用 [real_vlm 前两个分片](../benchmark/real_vlm.json)，仅加载 conversations 列。将本目录和同级的 `benchmark` 目录一起复制到可写位置，将 TOY 指向复制后的绝对路径。

```bash
export TOY_DATA="$BENCH_DATA/real_vlm"
export PYTHONPATH="$PWD:$TOY:$PYTHONPATH"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=4 CPU_AFFINITY_CONF=2 TASK_QUEUE_ENABLE=2
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STEPS=200 PAIRED=0 REVERSE=0
for MODE in native fused hot; do
    export MODE PERFORMANCE_OUTPUT="$TOY/$MODE"
    mkdir -p "$PERFORMANCE_OUTPUT"
    python -m torch.distributed.run --standalone --nproc-per-node=4 "$TOY/train.py"
done
python "$TOY/summarize.py"
export MODE=fused PAIRED=1 STEPS=80 PERFORMANCE_OUTPUT="$TOY/paired"
mkdir -p "$PERFORMANCE_OUTPUT"
python -m torch.distributed.run --standalone --nproc-per-node=4 "$TOY/train.py"
python "$TOY/paired_summary.py"
export REVERSE=1 PERFORMANCE_OUTPUT="$TOY/reverse"
mkdir -p "$PERFORMANCE_OUTPUT"
python -m torch.distributed.run --standalone --nproc-per-node=4 "$TOY/train.py"
python "$TOY/paired_summary.py"
```

训练任务将对话按顺序拼接为 UTF-8 字节流，使用独立的 256 项嵌入与输出投影，预测下一字节。每步每个 rank 处理 256 个目标，训练和验证各使用一个不同的 Parquet 分片。验证固定使用 8 个全局批次。禁用 Engram 和 DSA 索引辅助损失。专家权重按 EP 分片，共享参数梯度跨 rank 取均值，专家梯度按全局批量归一化。使用 FP32 主权重与 AdamW，学习率 0.0003，权重衰减 0.01。

按 rank 核对三组实验的数据与初始参数哈希。主图对比原生实现与融合实现，上排展示逐步训练 Loss 和 Grad Norm，下排展示两组对应指标的绝对差。验证集 Loss 保留在 CSV 的 `val` 列。开启 HotReplica 的实验仅用于交叉验证。

训练实验与计时实验分开进行，训练 CSV 中的 seconds 仅供排查。性能单独在同一组设备上依次执行关闭、开启、开启、关闭四轮，再按相反顺序复测四轮。每轮重建模型和优化器，统计第 21 至 80 步各 rank 最大时间。计时包含反向、梯度同步、范数计算和更新，排除验证与日志记录。规划计数包含验证前向，配对测试的计数在进程内累积。
