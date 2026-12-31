# Cosmos3-Nano Reasoner 视频问答 SFT

[独立配方](../../recipes/cosmos3_reasoner_nano.yaml)读取视频和问题，训练模型自回归生成文本回答。沿用 [Edge 的 VideoPhy-2 数据与环境](../cosmos3_reasoner_edge/README.md)，使用[仓内 Qwen3-VL](../modeling_qwen3_vl.py) 和 Transformers 4.57.1 的基础组件，预处理与学习率调度由配方负责。冻结视觉主干，训练 merger、深层视觉投影、语言模型及输出头。八卡 FSDP2 在前向后重新分片词嵌入、各解码层和输出头，控制 FP32 主权重的显存开销。

[NanoReasoner](model.py) 复用 [Reasoner.forward](../cosmos3_reasoner_edge/model.py)，沿用 Qwen3-VL 的完整序列布局。标签左移一位，末位填 `-100`。冻结视觉嵌入、位置和编码块，视觉合并层及语言分支保留梯度。

## 权重

默认目录为 `$ASSET_ROOT/hf_weights/Cosmos3-Nano-Reasoner`，使用包含视觉及语言权重的完整 Hugging Face Qwen3-VL 目录。加载时拒绝缺失或多余的权重。已准备好此目录时直接训练。

若原始分片不可读，但保留了由同一 [NVIDIA Nano 快照](https://huggingface.co/nvidia/Cosmos3-Nano/tree/2cb71cf6eccc2a8146b1fe1de958835cdb6266d1) 转出的 OmniMoT **基座** DCP，可用[恢复工具](convert.py)从 `net.language_model` 抽取所需权重。`NANO_METADATA` 放该版本的 `config.json`、分词器、预处理器、`chat_template.json` 和生成配置，`DCP_MODEL` 指向含 `.metadata` 的模型目录。工具按名称和形状核验所有目标张量并以 BF16 写入新目录，不覆盖已有快照。微调后的 DCP 会带入该次训练的更新。

```bash
python -m embodied.models.cosmos3_reasoner_nano.convert \
    --checkpoint "$DCP_MODEL" --snapshot "$NANO_METADATA" \
    --output "$ASSET_ROOT/hf_weights/Cosmos3-Nano-Reasoner"
```

2026-12-30 原 Nano 目录的 7 个分片读取时报 `Stale file handle`。复用了本地基座 DCP，补取配置、分词器文件及约 1.15 GB 的视觉权重用于交叉检查。转换后的 750 个张量与本地 DCP 映射一致，其中 351 个视觉张量与官方视觉文件逐一相等。原始分片未改写，未用通用 Qwen 权重替代。

## 运行

在 `embodied/` 下执行。`VIDEO_DATA` 指向含 `meta.json` 的对话目录。可按[数据准备说明](../../../../benchmarks/training/REASONER.md)设置 `RAW`，以下第一条命令复现本次使用的 16 条对话。

```bash
VIDEO_DATA="$ASSET_ROOT/data/VideoPhy2/nano_example"
python -m benchmarks.training.prepare_videophy2 "$RAW" "$VIDEO_DATA" --archive-order --limit 16
embodied-train cosmos3_reasoner_nano --set data.path="$VIDEO_DATA" --check
torchrun --standalone --nproc_per_node=8 -m embodied.train cosmos3_reasoner_nano \
    --set data.path="$VIDEO_DATA" --steps 2 --output-dir outputs/nano-reasoner-smoke
```

首次短程实验使用八卡全局 batch 8，保留 50 步学习率周期。两次更新的损失为 0.363665、0.392183，单卡峰值约 36.37 GiB。观察到投影层权重变化，8 个冻结探针保持不变。该次短程实验保留。后续在独立环境下完成[八卡 100 步精度对照、续训与导出重载](../../../../benchmarks/training/VIDEO.md)。

在本轮八卡续训验证中，两次独立启动在首步遇到设备流同步超时。复跑时可在 `torchrun` 前设置 `HCCL_OP_EXPANSION_MODE=HOST`。这项设置只用于排查续训，未改变默认配方或计时设置。[实测与限制](../../../../benchmarks/training/README.md#modeling)
