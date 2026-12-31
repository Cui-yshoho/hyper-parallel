# Cosmos3 视频训练对照

[训练面板](EmbodiedBench.html) · [Edge Generator 配方](../../src/embodied/models/cosmos3_generator_edge/README.md) · [Nano Reasoner 配方](../../src/embodied/models/cosmos3_reasoner_nano/README.md) · [Edge Reasoner 三方对照](REASONER.md) · [仓内训练前向复测](README.md#modeling)

两个任务均从原始视频开始，独立计入解码、组批、前反向、裁剪和优化器更新。视频生成按片段和有效帧计量，视频问答按对话计量。二者都没有机械臂、动作标签或闭环成功率。以下为历史对照。面板在“全部实验”保留当时与 DrivingSDK 匹配的三方实测，损失差按补丁版减 HF 计算。[最新复测](MODELING.md)使用仓内 Qwen3-VL 与 Cosmos3 MoT 主干。

## 2026-12-31 DrivingSDK 对照

基于 `2cb4f976` 和本次适配，在 Ascend910_9382 上使用 CANN 9.1.0、Python 3.12.15、PyTorch 2.10.0、torch-npu 2.10.0.post7 和确定性算法。两个独立环境分别使用 Transformers 4.57.1（Nano，种子 1993）和 5.22.2（Edge，种子 42）。

两项都使用 [DrivingSDK 7a93fc02](https://gitcode.com/Ascend/DrivingSDK/tree/7a93fc026bce5949a2263d1cc341968486dcfa61/model_examples/Cosmos3) 的 `cosmos3.patch` 和 [Cosmos Framework 245d2b93](https://github.com/NVIDIA/cosmos-framework/tree/245d2b934c1a0a164d55193b90f724cc99760473)。对照[仓内模型复测](README.md#modeling)归档的 HF 和 WorldTrainer 逐步记录，先运行 100 步核对轨迹，再独立计时三轮，每轮 60 步，前 10 步预热。面板使用后 50 步总耗时的中位数和三个窗口中的最大已分配显存。精度页的最大绝对损失差包含全部 60 步。三方分时测量，主机负载可能不同。

- **Nano Reasoner** 使用补丁版 Qwen3-VL、VideoPhy-2 处理器和调度器，沿用八卡 FSDP2 分片、冻结范围、有效回答 token 加权与 AdamW 更新。通过补丁工作树的 `parallelize_vlm.apply_ac` 在 FSDP2 分片前对 36 个文本层和 27 个视觉层启用非重入重计算，并检查覆盖层数。每步取八卡最大耗时，吞吐按全局 batch 8 计算。
- **Edge Generator** 在同一单卡 9 帧配方中，用[适配器](drivingsdk/edge_generator.py)将全部 28 层替换为补丁版 `MoTDecoderLayer`。保留 Diffusers 的视频处理、VAE、位置编码构造、输入输出投影和原参数对象，检查参数集合与冻结范围。该值衡量这套适配的端到端训练，不能代表 DrivingSDK 示例的八卡训练性能。

| DrivingSDK 任务 | 三轮 50 步耗时（秒） | 样本/秒 | 毫秒/步 | GiB/卡 | 60 步最大绝对损失差 | 100 步最大绝对损失差 |
|---|---|---:|---:|---:|---:|---:|
| Nano Reasoner · 八卡 FSDP2 | 116.997、115.614、117.060 | 3.419 | 2339.9 | 29.579 | 0.036397 | 0.036397 |
| Edge Generator · MoT 层适配 | 37.730、37.278、36.468 | 1.341 | 745.6 | 31.207 | 0.011057 | 0.011057 |

两个任务的损失都从第 1 步出现差异。按 60 步和 100 步分别计算，Nano 的平均有符号损失差为 +0.003292 和 +0.002239，Edge 为 −0.000620 和 −0.000308。Edge 适配版每秒处理 12.072 帧。两个任务各自的三轮计时中，60 步的损失、梯度范数、抽检梯度和更新均可逐步复现。六个计时窗口的设备进程采样均未发现同卡共享。

Nano 首次启动遇到通信等待，另一轮与同机任务发生 HCCL 端口冲突。只设置 HF 重计算开关的试跑未实际覆盖补丁版的模型层，前三步仅用于诊断。Edge 初次将带填充的序列偏移用于未填充输入，首步报错，改用实际长度后重新启动。以上尝试均未计入结果。

每步要求样本、输入张量摘要、序列长度、监督量、学习率与对应 HF 记录一致。DrivingSDK 独立报告损失差，数值差异不等于下游任务质量下降。HF 与 WorldTrainer 仍要求损失、梯度范数、抽检梯度和实际更新逐步完全一致。下方为早期双端实验，面板采用后续复测记录。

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

在 `embodied/` 下运行。按[数据说明](REASONER.md)准备 `RAW`，按上方各模型说明准备 `ASSET_ROOT`。每个任务分别设置 `REF_PYTHON`、`WORLD_PYTHON` 和新的 `OUT`。参考端使用独立的解释器及其依赖，HF 侧仅 Nano 需要安装指定版本的 Cosmos Framework。Generator 的基准脚本还会检查两端导入的 Diffusers 代码来自指定的干净 Git 工作树。常规训练不检查 Git 仓库。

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

### 补测 DrivingSDK

沿用上方的任务配置和 `OUT`。设置 `COSMOS` 和 `DRIVING` 分别指向 NVIDIA 和 DrivingSDK 的 Git 工作树，`SDK_PYTHON` 指向与所选任务 HF 环境同版本的解释器，另安装对应的 Cosmos Framework 依赖。两个任务的 SDK 进程都从补丁工作树导入 `cosmos_framework`，启动时核对提交和完整补丁摘要。Edge 还需在该环境提供同版 Diffusers。以下为每个任务独立的 Bash 命令。

```bash
set -eu
SDK_OUT="$OUT/sdk"
mkdir -p "$SDK_OUT"
test "$(git -C "$DRIVING" rev-parse HEAD)" = 7a93fc026bce5949a2263d1cc341968486dcfa61
git -C "$COSMOS" worktree add --detach "$(realpath "$SDK_OUT")/cosmos" 245d2b934c1a0a164d55193b90f724cc99760473
git -C "$SDK_OUT/cosmos" apply "$(realpath "$DRIVING/model_examples/Cosmos3/cosmos3.patch")"
for slot in accuracy 0 1 2; do
  steps=60
  if [ "$slot" = accuracy ]; then steps=100; fi
  PYTHONPATH="$SDK_OUT/cosmos:${PYTHONPATH:-}" "$SDK_PYTHON" "${launch[@]}" -m "$MODULE" drivingsdk \
    --data "$OUT/data" --pretrained "$WEIGHTS" --steps "$steps" \
    --reference "$OUT/$slot/hf" --output "$SDK_OUT/$slot/drivingsdk"
done
"$WORLD_PYTHON" -m benchmarks.training.video_report "$MODEL" "$OUT" --drivingsdk "$SDK_OUT"
```

发布时在汇总命令末尾加 `--panel benchmarks/training/EmbodiedBench.html --source "日期和版本"`。三方记录必须能逐步复核，三次计时必须独立且同一实现的数值轨迹可重复。仅发布双端记录时会清除该任务旧的 DrivingSDK 值，防止误配。
