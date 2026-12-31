# Cosmos3-Edge Reasoner · VideoPhy-2 SFT

[训练面板](EmbodiedBench.html) · [Edge 训练配方](../../src/embodied/models/cosmos3_reasoner_edge/README.md) · [Nano 训练配方](../../src/embodied/models/cosmos3_reasoner_nano/README.md) · [独立视频生成](../../src/embodied/models/cosmos3_generator_edge/README.md) · [仓内训练前向复测](README.md#modeling)

Reasoner 根据视频和问题生成文本，在 VideoPhy-2 上学习物理合理性评分。Generator 根据文本生成视频。两个任务均无需动作标签、机械臂或仿真器。以下三方结果仅适用于 Edge Reasoner。

## 2026-12-30 独立训练复测

WorldTrainer 的候选环境只使用本项目、Transformers 4.57.1 等组件和本地资产，无法导入 `cosmos_framework`。HF SigLIP2 和 Qwen3-VL 提供视觉、视频处理与位置编码组件，仓内负责 Edge 参数映射、投影、交替解码层和监督掩码。数据脚本读取原始 CSV 与 ZIP，使用 [NVIDIA 的物理常识评分模板](videophy2_pc.txt)及其[许可](LICENSE.Cosmos)。新生成的 100 条对话、视频和清单逐文件复核一致。

本次重新运行候选端，使用下方已归档的 NVIDIA 与 DrivingSDK 同配方对照。NVIDIA 100 步基准与候选端的输入摘要、有效标签数、学习率、损失、梯度范数、投影层和首层归一化的梯度与更新逐步完全一致。三轮各 60 步的这些指标也完全一致。新候选端在每一步检查两处张量，汇总时验证安装的训练代码摘要，历史结果仍按上游提交和补丁校验。

| 单卡 | 样本/秒 | 毫秒/步 | 峰值 GiB | 100 步最大绝对损失差 |
|---|---:|---:|---:|---:|
| NVIDIA | 0.700 | 1429.3 | 34.604 | 参考 |
| WorldTrainer 独立版 | 0.767 | 1303.7 | 34.633 | 0 |
| DrivingSDK | 0.729 | 1372.4 | 34.569 | 0.104793 |

独立版各轮预热 10 步，后 50 步分别用时 65.290、65.183、65.095 秒。候选端吞吐比归档 NVIDIA 中位数高 9.6%，两次计时未同时运行。普通入口另用全局 batch 1、顺序取样、50 步计划和确定性算法复核第 1 步中断后恢复到第 2 步，670 个模型张量、699 个优化器张量、参数组与随机状态一致。导出后在独立环境核对所有权重和对话处理。该结果限于当前训练轨迹，保留早期偏差记录。

## 2026-12-30 原适配器单卡实测

| 实现 | 样本/秒 | 毫秒/步 | 峰值 GiB | 100 步最大绝对损失差 | 60 步最大绝对损失差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| NVIDIA 官方模型 | 0.700 | 1429.3 | 34.604 | 参考 | 参考 |
| DrivingSDK | 0.729 | 1372.4 | 34.569 | 0.104793 | 0.124608 |
| WorldTrainer | 0.690 | 1450.3 | 34.604 | 0（复测） | 0 |

WorldTrainer 吞吐比 NVIDIA 低 1.45%，三轮计时区间重叠。DrivingSDK 的数值从第 1 步起有差异，100 步和 60 步的平均有符号损失差分别为 +0.002595、+0.004370，均按该实现减 NVIDIA 计算。它作为性能参考，未通过逐步精确匹配。训练损失差无法判定留出集评分准确率。

- **精度**。三方各训练 100 步。WorldTrainer 与 NVIDIA 在换卡复测和另一次独立复核中，逐步损失、学习率、梯度范数和两处抽检的梯度及更新量均完全相同。首次运行第 19 步损失分别为 0.416003、0.451467，全程最大绝对差 0.119753。根因未定，尚不能保证每次启动都逐位一致。
- **性能**。每种实现独立启动三次，每轮 60 步，前 10 步预热。取每轮后 50 步的总耗时，用三轮中位数计算吞吐和步时，显存取三个窗口最大已分配值。NVIDIA 三轮耗时为 71.225、74.484、71.463 秒，WorldTrainer 为 73.942、72.514、72.201 秒，DrivingSDK 为 68.618、68.470、70.203 秒。不同设备上有并行作业，主机负载可能影响计时。
- **复现情况**。NVIDIA 和 WorldTrainer 三轮 60 步全部对齐。DrivingSDK 首批三次启动有一轮从第 32 步起与另外两轮不同，轮间最大绝对差为 0.058850，首批中位吞吐为 0.721 样本/秒。表中使用整组重新测量并通过轮间一致性检查的三轮 DrivingSDK 结果。面板的 DrivingSDK 列始终按 60 步轨迹计算。60 步与 100 步分别使用对应长度的余弦周期，不能截取长轨迹替代短轨迹。

## 比较范围

在 Ascend 910（`Ascend910_9382`）上使用 Python 3.12、PyTorch 2.10、torch-npu 2.10.0.post7、CANN 9.1.0 和 Transformers 4.57.1。WorldTrainer 基于 `ef652b84` 加本次适配。使用 [Edge 09e9b121](https://huggingface.co/nvidia/Cosmos3-Edge/tree/09e9b1216e26fbd0e7e3e8472b0b5e5953335c81)，本次复核了两个 Transformer 分片、视觉编码器及 VAE 的 SHA-256。

[驱动脚本](reasoner.py)在独立进程内调用 NVIDIA 原版模型、处理器和调度器，或加载应用 [DrivingSDK 7a93fc02](https://gitcode.com/Ascend/DrivingSDK/tree/7a93fc026bce5949a2263d1cc341968486dcfa61/model_examples/Cosmos3) 补丁的同版实现。两者共用单卡训练循环。WorldTrainer 走自己的 `update()`。这是受控的模型实现对照，未运行两套官方八卡启动脚本。三方共用 PyAV 视频读取规则，计时覆盖解码、组批、搬运、前后向和更新。每步在计时外额外预处理同一条对话核对输入，存在文件缓存预热效应。

固定种子 1993，启用确定性算法，顺序采样，全局 batch 1。使用 FP32 主权重、BF16 自动混合精度、SDPA 和激活重计算。AdamW 峰值学习率 1e-6，前 5 步预热，betas 为 (0.9, 0.95)，权重衰减 0.1，梯度裁剪 1.0。每步保存对话 ID、预处理张量摘要、有效监督量、实际学习率、损失、梯度范数及投影层和首层归一化权重的梯度与更新量，共抽查 3,200 个元素。未比较全部参数及优化器状态。

## 复跑

从 `embodied/` 目录执行。参照 [Edge 环境说明](../../src/embodied/models/cosmos3_reasoner_edge/README.md) 安装依赖。`COSMOS` 指向 NVIDIA Cosmos Framework 的本地 Git 仓，`DRIVING` 指向上述 DrivingSDK 版本。`RAW` 指向 [VideoPhy-2 5c2a6959](https://huggingface.co/datasets/videophysics/videophy2_train/tree/5c2a69593b39d28a77ef2b9dbf7acbd2b9f38f6c) 的 `videophy2_training.csv` 和 `videophy2_train.zip` 所在目录。`OUT` 需指向新目录，`ASSET_ROOT` 指向资产根目录。

```bash
set -e
mkdir -p "$OUT"
OUT=$(realpath "$OUT")
base=245d2b934c1a0a164d55193b90f724cc99760473
git -C "$COSMOS" worktree add --detach "$OUT/nvidia" "$base"
git -C "$COSMOS" worktree add --detach "$OUT/drivingsdk" "$base"
git -C "$OUT/drivingsdk" apply "$(realpath "$DRIVING/model_examples/Cosmos3/cosmos3.patch")"
for n in 60 100; do
    python -m benchmarks.training.prepare_videophy2 \
        "$RAW" "$OUT/data$n" --limit "$n"
done
```

按 CSV 顺序取压缩包中能匹配到的前 60 或 100 条，末条 ID 分别为 `conversation_0065` 和 `conversation_0108`。使用 NVIDIA 默认 `pc` 回答模板。指定一张空闲 NPU，每次启动独立进程。按以下命令复跑时，仅参考端需要上游框架和依赖，`REF_PYTHON` 指向参考环境的 Python。WorldTrainer 一旦损失、梯度范数或逐步探针偏离已完成的 NVIDIA 轨迹即停止。

```bash
set -e
export ASCEND_RT_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4
for run in accuracy run1 run2 run3; do
    steps=60
    if [ "$run" = accuracy ]; then steps=100; fi
    for impl in nvidia world drivingsdk; do
        ref=()
        if [ "$impl" != nvidia ]; then ref=(--reference "$OUT/$run/nvidia"); fi
        runner=(python)
        if [ "$impl" != world ]; then
            runner=(env PYTHONPATH="$OUT/$impl:${PYTHONPATH:-}" "$REF_PYTHON")
        fi
        "${runner[@]}" -m benchmarks.training.reasoner "$impl" \
            --pretrained "$ASSET_ROOT/hf_weights/Cosmos3-Edge" --data "$OUT/data$steps" \
            --steps "$steps" --output "$OUT/$run/$impl" "${ref[@]}"
    done
done
cp benchmarks/training/EmbodiedBench.html "$OUT/panel.html"
python -m benchmarks.training.reasoner_report "$OUT/accuracy" "$OUT/run1" "$OUT/run2" "$OUT/run3" \
    --panel "$OUT/panel.html" --source "$(date +%F) · VideoPhy-2" > "$OUT/report.json"
```

[汇总工具](reasoner_report.py)核对源码版本及补丁摘要、配置、资产描述、样本、学习率、数值有效性、更新证据和轮间一致性。保留每个目录的 `manifest.json`、`metrics.jsonl` 和逐步探针文件。省略 `--panel` 与 `--source` 可只输出统计结果。

直接调用该汇总工具默认检查三方。只测 NVIDIA 与 WorldTrainer 时，在上面的汇总命令后加 `--pair-only`，工具会跳过 DrivingSDK 目录，并在更新面板时清除该任务旧的第三方结果。使用[统一入口](README.md)时默认只测双端，加 `--with-drivingsdk` 才会追加第三方实测。
