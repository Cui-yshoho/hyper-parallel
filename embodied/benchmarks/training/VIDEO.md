# Cosmos3 视频训练对照

[训练面板](EmbodiedBench.html) · [Edge Generator 配方](../../src/embodied/models/cosmos3_generator_edge/README.md) · [Nano Reasoner 配方](../../src/embodied/models/cosmos3_reasoner_nano/README.md) · [Edge Reasoner 三方对照](REASONER.md) · [仓内训练前向复测](README.md#modeling)

两个任务均从原始视频开始，独立计入解码、组批、前反向、裁剪和优化器更新。视频生成按片段和有效帧计量，视频问答按对话计量。二者都没有机械臂、动作标签或闭环成功率。面板的 DrivingSDK 列仅显示同任务、同配方的实测。这里没有可匹配的第三方记录。

## 2026-12-30 实测

在 Ascend 910 上使用 PyTorch 2.10.0、torch-npu 2.10.0.post7 和确定性算法。先各跑 100 步，再用新进程各跑三轮，每轮 60 步，去掉前 10 步。吞吐和步时用三轮总耗时的中位数，显存取三个计时窗口的最大已分配值。节点另有并行作业，个别窗口存在设备共享，耗时会随负载波动。

| 任务和实现 | 三轮 50 步耗时（秒） | 样本/秒 | 毫秒/步 | GiB/卡 |
|---|---|---:|---:|---:|
| 文生视频 · Diffusers | 49.754、49.167、51.286 | 1.005 | 995.1 | 31.226 |
| 文生视频 · WorldTrainer | 50.199、47.605、55.239 | 0.996 | 1004.0 | 31.225 |
| 视频问答 · HF Qwen3-VL | 123.144、120.840、120.938 | 3.307 | 2418.8 | 36.369 |
| 视频问答 · WorldTrainer | 123.684、120.259、119.832 | 3.326 | 2405.2 | 36.369 |

### Edge Generator

[对照脚本](generator.py)在单卡上直接调用 [Diffusers 6ad35739](https://github.com/huggingface/diffusers/tree/6ad357395d936c4d27347463f938cdbb400a6e59) 的 Cosmos3OmniPipeline 组件，以独立的解码、输入拼接、生成参数选择及 AdamW 更新循环作为参考。两端共享 Diffusers 的 VAE、分词、位置构造与 Transformer 实现，使用 Transformers 5.22.2。此结果覆盖该开源组件下的训练配方，无法据此判断 NVIDIA 原生训练器的数值。

按 CSV 顺序读取 100 个不同视频，每次更新一段 192 × 320 的 9 帧视频，共监督 3,456,000 个潜变量元素。两端逐步核对文本、位置、时间、带噪潜变量、学习率、损失、梯度范数和输入输出投影偏置的梯度与更新，100 步及三轮计时均完全一致。第 1、100 步损失为 0.290794、0.464462。参考端与 WorldTrainer 分别为 9.045、8.964 帧/秒。不同视频和噪声下的首尾损失不能用于判断生成质量。

独立训练从第 1 步续训至第 2 步，与连续训练的 549 个模型张量、951 个优化器张量、参数组和随机状态一致。重载导出的 Diffusers 流水线后核对全部 Transformer 权重，并生成 9 帧有限、非恒定的 RGB 视频。

### Nano Reasoner

[八卡脚本](nano_reasoner.py)的参考端直接加载 Transformers 4.57.1 的 Qwen3VLForConditionalGeneration，调用 [NVIDIA b52271d8](https://github.com/NVIDIA/cosmos-framework/tree/b52271d822c7559a255a7874011e6a2e115735fc) 的 VideoPhy2Processor 和预热余弦调度，独立执行监督 token 加权、反向与 AdamW 更新。候选端只使用本项目和基础组件。两端复用视频读取、HF 骨干、PyTorch FSDP2 分片与裁剪，不能视为 NVIDIA 完整训练入口的对照。

全局 batch 8，每卡一条对话。100 步共 800 条不同对话、1,600 个有效回答 token，首末损失为 0.812509、0.446440。100 步及三轮计时的逐卡输入、监督量、学习率、损失、梯度范数、首层输入归一化权重和视觉合并层偏置的梯度与更新完全一致。每步取八卡最大耗时。100 步与 60 步分别按各自周期调度，跨周期只比较输入工作量，同周期检查全部数值。

另用原 16 条对话和 50 步学习率周期，开启确定性算法，全局 batch 8。第 1 步保存后重启进程完成第 2 步，与连续训练的每卡 750 个模型张量、1,269 个优化器张量、参数组、随机状态及逐步指标一致。HF 导出可由独立环境重新加载 750 个权重张量和处理器，真实对话能生成监督标签。

## 复跑

在 `embodied/` 下运行。按[数据说明](REASONER.md)准备 `RAW`，按上方各模型说明准备 `ASSET_ROOT`。每个任务分别设置 `REF_PYTHON`、`WORLD_PYTHON` 和新的 `OUT`。参考端使用独立的解释器及其依赖，只有 Nano 参考端需要安装指定版本的 Cosmos Framework。Generator 的基准脚本还会检查两端导入的 Diffusers 代码来自指定的干净 Git 工作树。常规训练不检查 Git 仓库。

```bash
# 文生视频。两端都使用指定版本的 Diffusers。
export ASCEND_RT_VISIBLE_DEVICES=0
MODEL=cosmos3_generator_edge
MODULE=benchmarks.training.generator
WEIGHTS="$ASSET_ROOT/hf_weights/Cosmos3-Edge"
DEVICES=1
```

```bash
# 视频问答。两端都使用 Transformers 4.57.1。
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
MODEL=cosmos3_reasoner_nano
MODULE=benchmarks.training.nano_reasoner
WEIGHTS="$ASSET_ROOT/hf_weights/Cosmos3-Nano-Reasoner"
DEVICES=8
```

选定一组设置后运行下方命令。每次更新结束立即检查证据，首处差异会终止候选进程。计时不包含证据写盘、输入哈希及跨实现比较。[汇总程序](video_report.py)重新读取张量校验摘要，拒绝缺步、重复测量、来源或配置变化。按需给最后一条命令添加 `--panel benchmarks/training/EmbodiedBench.html --source "日期和版本"` 以更新对应行。

```bash
set -eu
"$WORLD_PYTHON" -m benchmarks.training.prepare_videophy2 "$RAW" "$OUT/data" --limit "$((100 * DEVICES))"
launch=()
if [ "$DEVICES" -gt 1 ]; then
  launch=(-m torch.distributed.run --standalone --nproc-per-node="$DEVICES")
fi
for slot in accuracy 0 1 2; do
  steps=60
  if [ "$slot" = accuracy ]; then steps=100; fi
  args=(-m "$MODULE" --data "$OUT/data" --pretrained "$WEIGHTS" --steps "$steps")
  "$REF_PYTHON" "${launch[@]}" "${args[@]}" hf --output "$OUT/$slot/hf"
  "$WORLD_PYTHON" "${launch[@]}" "${args[@]}" world --reference "$OUT/$slot/hf" --output "$OUT/$slot/world"
done
"$WORLD_PYTHON" -m benchmarks.training.video_report "$MODEL" "$OUT"
```
