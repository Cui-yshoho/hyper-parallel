# DrivingSDK 训练性能对照

[返回训练基准](../README.md) · [查看分模型面板](../EmbodiedBench.html)

本轮以 [DrivingSDK 7a93fc02](https://gitcode.com/Ascend/DrivingSDK/tree/7a93fc026bce5949a2263d1cc341968486dcfa61/model_examples) 的补丁为第三种实现，复用 EmbodiedBench 的数据、权重和计时方法。原参考端和 WorldTrainer 沿用[同日通过 100 步精度对照的记录](../README.md#training-performance-1228)。补丁版单独记录，未替换正式基线。

## 2026-12-31 视频训练补测

[Nano Reasoner 与 Edge Generator 实测及复跑](../VIDEO.md)沿用本页的 DrivingSDK 版本。前者使用补丁版 Qwen3-VL，八卡 FSDP2，每卡一条视频对话。后者在 Diffusers 单卡 9 帧配方中运行补丁版全部 28 层 MoT 解码器，保留原视频处理、VAE 和输入输出投影。两项均从原始视频开始计时，逐步核对输入和学习率。面板按三轮各 50 个有效计时步的中位耗时计算吞吐，损失差覆盖完整 60 步。

## 2026-12-31 模型解耦复测

沿用 `7a93fc02` 补丁，按[本轮训练计划](../MODELING.md)复测。两组 VLA 使用本次官方回放的原始输入文件，比对初始权重和逐批 SHA-256。两套 OpenWAM 核对完整计划、实际环境、资产、采样顺序与有效监督量。Fast-WAM 的计划未变，重新校验原三轮结果。每组 60 步损失在三轮中可重复，差值均按补丁版减原参考计算。表中吞吐只作性能参考。

| 模型与对照 | 三轮计时（秒） | 补丁版样本/秒 | 峰值 GiB | 最大绝对差 | 有符号均值 |
|---|---|---:|---:|---:|---:|
| π0.5 · OpenPI 回放 | 14.834 / 15.343 / 15.078 | 3.316 | 18.510 | 4.47e-8 | 1.754e-9 |
| GR00T · Isaac 回放 | 17.681 / 17.728 / 17.731 | 2.820 | 30.954 | 0.367315 | 0.007670 |
| OpenWAM-α | 82.962 / 78.664 / 84.596 | 0.603 | 56.970 | 0.624017 | 0.090280 |
| Cosmos3-Edge 联合训练 | 38.605 / 42.498 / 41.519 | 1.204 | 15.316 | 0 | 0 |
| Fast-WAM | 71.291 / 63.690 / 73.728 | 0.701 | 56.966 | 1.431127 | −0.08929 |

## 2026-12-30 OpenWAM 两套独立训练复测

使用 DrivingSDK `7a93fc02` 补丁和指定的 OpenWAM `1e103e1c`，分别对齐 [α](../README.md#alpha-standalone) 与 [Edge](../README.md#edge-wam-standalone) 的当前训练计划、环境、资产、窗口及有效监督量。每轮单卡预热 10 步、计时 50 步，同一补丁三轮的 60 步损失序列可重复。损失差按补丁版减 OpenWAM `74457862` 计算，未检查补丁端的完整梯度和参数更新。

| 配方 | 三轮补丁版耗时（秒） | 补丁版样本/秒 | 峰值 GiB | 最大绝对差 | 有符号均值 |
|---|---|---:|---:|---:|---:|
| OpenWAM-α | 79.113 / 91.523 / 83.712 | 0.597 | 56.970 | 0.624017 | 0.090280 |
| Cosmos3-Edge 联合训练 | 37.824 / 40.451 / 38.807 | 1.288 | 15.316 | 0 | 0 |

α 从第 1 步开始出现差异，仅作为性能参考。面板使用本次两组配对复测，保留下方历史结果。

## 2026-12-30 Cosmos3-Edge Reasoner

[VideoPhy-2 三方训练](../REASONER.md)独立于下方的 Edge 视频与动作联合训练。DrivingSDK 使用其 Cosmos3 补丁及指定的 NVIDIA 基点，单卡吞吐 0.729 样本/秒，100 步最大绝对损失差 0.104793。

## 2026-12-30 Fast-WAM 补测

Fast-WAM 行采用这次补测。切换其他对照方式时，标注“另测”的数字保留 DrivingSDK 自己的设备数、全局 batch 和计时范围。GR00T 对应 Isaac 单卡回放，π0.5 对应 OpenPI 单卡 32 维回放，OpenWAM-α 和 Edge 对应单卡端到端训练。

| 模型 | 原参考 | WorldTrainer | DrivingSDK | WT 相对补丁版 | 补丁版毫秒/步 | 补丁版峰值 GiB | 最大绝对差 | 有符号均值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast-WAM | 0.522 | 0.500 | 0.701 | -28.67% | 1425.8 | 56.966 | 1.431 | -0.08929 |

复用 [12 月 29 日常驻加预取的双端基线](../README.md#fastwam-performance)，本次只重跑 DrivingSDK。三个独立单卡进程使用相同的训练计划、资产和采样窗口，各预热 10 步、计时 50 步。常驻和预取选项只作用于 WorldTrainer。补丁版的三轮计时分别为 71.291、63.690 和 73.728 秒。三轮损失可重复，与原参考从第 1 步起存在差异，仅作性能参考。

## 2026-12-28 实测

| 模型 | 原参考 | WorldTrainer | 补丁版 | WT 相对补丁版 | 补丁版步时 | 补丁版峰值 | 最大绝对差 | 有符号均值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GR00T N1.7 · Isaac | 2.515 | 2.469 | 2.701 | -8.58% | 370.2 | 30.954 | 0.3673 | 0.00767 |
| π0.5 · OpenPI | 2.891 | 3.551 | 3.466 | +2.47% | 288.5 | 18.510 | 4.47e-08 | 1.754e-09 |
| Fast-WAM | 0.517 | 0.318 | 0.681 | -53.37% | 1468.5 | 56.966 | 1.431 | -0.08929 |
| OpenWAM-α | 0.334 | 0.229 | 0.590 | -61.27% | 1694.6 | 56.970 | 0.624 | 0.09028 |
| Cosmos3-Edge | 1.367 | 1.233 | 1.232 | +0.04% | 811.4 | 15.316 | 0 | 0 |
| Cosmos3-Nano · 8 卡 | 2.426 | 2.436 | 2.915 | -16.42% | 2744.9 | 30.261 | 9.638 | 0.502 |

三轮补丁测试各自的 60 步损失序列都可重复。Edge 与原参考的 60 步损失完全一致，尚未逐步检查梯度和权重。其余五组在第 1 步已出现差异。Fast-WAM 和 OpenWAM-α 的吞吐差距最大，现阶段只能用于定位性能问题。

每行只比较同一任务。吞吐为全局样本/秒，步时为毫秒，峰值为每卡分配显存 GiB。前三列取三轮吞吐中位数，变化按 WorldTrainer 除以补丁版再减 1 计算。最大绝对差和有符号均值使用补丁版损失减原参考损失，覆盖预热和计时共 60 步。原参考端和 WorldTrainer 的精度结论不延伸到补丁版。

- 运行环境为 Ascend 910、CANN 9.1.0、PyTorch 2.10.0、torch-npu 2.10.0.post7。具身代码基于 `f28d792f` 和本轮适配。各次从基座重启，固定种子 42，预热 10 步，计时 50 步。Nano 为 8 卡 FSDP2，全局 batch 8，按最慢卡耗时计算。其余为单卡 batch 1。不同卡上的并发进程共享主机和存储。版本、适配和负载均可能影响时间，无法单独归因于某项优化。
- **Isaac-GR00T、OpenPI** 使用同一份 60 批预处理输入。检查逐批 SHA-256 和初始权重，计入上卡、前反向、裁剪和 AdamW 更新。GR00T 启用 QWen3VLNPU，OpenPI 按补丁默认设置裁掉全掩码图像和无效文本。两者终点抽样均有差异。OpenPI 使用 32 维目标，LeRobot 的 7 维结果另列。未执行两套官方完整训练脚本。
- **Fast-WAM、OpenWAM-α、Edge** 使用原生在线训练循环。核对资产清单、采样窗口、有效监督量和优化器步数。单卡 Accelerate 保留 BF16 参数，关闭额外 autocast。旧 FastWAM 复用基线的 LeRobot v3 读取器，在计时内用旧版模型编码文本。旧 OpenWAM 去掉不存在的 speed_preset 参数，初始化单进程 Gloo。Edge 借用打过补丁的 OpenWAM 单系统配方，不能据此判断 NVIDIA 纯视频训练性能。
- **Nano** 将 Cosmos3 补丁用于同一个 DROID 三相机联合训练任务。旧版 pipeline 直接执行更新。核对八卡前两步输入哈希和初始化频率，比较每轮 50 步的监督量、DCP 元数据和优化器计数。损失对照取原精度记录的前 60 步。前两步已观察到梯度与更新抽样差异。DrivingSDK 示例中的纯视频任务不在这张表内。
- 这些数字只反映上述训练任务。补丁版本与原参考提交也不同。对 Fast-WAM 和 OpenWAM-α，应先在各自固定提交上核对噪声、扩散时间步和分项损失，再评估性能改动。

## 1. 准备独立源码目录

在 `embodied/` 执行。先按[模型说明](../../../README.md)与[训练基准](../README.md)准备好对应的原参考和 WorldTrainer 双端结果。下文 `BASE` 指向某一组已有结果，`OUT` 指向该模型一个全新的输出目录。使用绝对路径。不要在原参考仓库上应用补丁。

```bash
export SDK_WORK=/path/to/new-workspace
export BASE=/path/to/one/validated/pair
export OUT=/path/to/new/model-output
export ASSET_ROOT=/path/to/assets
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONHASHSEED=42
export ASCEND_RT_VISIBLE_DEVICES=0
mkdir -p "$SDK_WORK"
git clone https://gitcode.com/Ascend/DrivingSDK.git "$SDK_WORK/DrivingSDK"
git -C "$SDK_WORK/DrivingSDK" checkout --detach 7a93fc026bce5949a2263d1cc341968486dcfa61

prepare_upstream() (
  set -e
  local checkout="$SDK_WORK/$1" patch="$SDK_WORK/DrivingSDK/model_examples/$4"
  git clone "https://github.com/$2.git" "$checkout"
  git -C "$checkout" checkout --detach "$3"
  git -C "$checkout" apply --check "$patch"
  git -C "$checkout" apply "$patch"
  git -C "$checkout" apply --reverse --check "$patch"
)
# 按需只执行相应行
prepare_upstream isaac NVIDIA/Isaac-GR00T e5749287857afd97b78f1147166137de29746392 GR00T-N1.7/gr00t_n1d7.patch
prepare_upstream openpi Physical-Intelligence/openpi 15a9616a00943ada6c20a0f158e3adb39df2ccac Pi-0.5/openpi/openpi.patch
prepare_upstream fastwam yuantianyuan01/FastWAM 45d8e1458921d83f8ad6cf9ce993d371208dabd0 FastWAM/fastwam.patch
prepare_upstream openwam OpenWAM-Official/OpenWAM 1e103e1c61905c230dab6b0f99980370cf2f9e3c OpenWAM/OpenWAM.patch
prepare_upstream cosmos NVIDIA/cosmos-framework 245d2b934c1a0a164d55193b90f724cc99760473 Cosmos3/cosmos3.patch
```

## 2. 选一条路径运行

每种模型使用与原参考相符的独立环境，并在该环境中安装本项目。每轮由新进程运行。下方命令在 Bash 中执行。

### GR00T N1.7 或 π0.5

`$BASE/accuracy` 需要保留原始批次与双端精度记录，`$BASE/reference` 和 `$BASE/worldtrainer` 各有三轮回放。使用 [Isaac 与 OpenPI 的依赖版本](../README.md#training-performance-1228)。Isaac 使用补丁仓库的 Python patcher。OpenPI 使用对应的 transformers_replace。

```bash
# Isaac 环境执行以下三行。仅暴露 Python patcher，避免载入无关的编译扩展。
mkdir -p "$SDK_WORK/patcher/mx_driving"
ln -s "$SDK_WORK/DrivingSDK/mx_driving/patcher" "$SDK_WORK/patcher/mx_driving/patcher"
export PYTHONPATH="$SDK_WORK/isaac:$SDK_WORK/patcher:$PYTHONPATH"
# OpenPI 环境改为仅执行下一行
# export PYTHONPATH="$SDK_WORK/openpi/src:$PYTHONPATH" DROP_MASKED_IMG=1 TRIM_LANG=1

for i in 0 1 2; do
  python -m benchmarks.training.drivingsdk.replay "$BASE/accuracy" "$OUT/$i" || break
done
```

### Fast-WAM、OpenWAM-α 或 Cosmos3-Edge

`$BASE/performance/plan.json` 使用 `--spatial` 单卡计划。Fast-WAM 保留未修改的 `7faa7110` 工作区作为 v3 读取器来源。下面的目录移动只在新建的补丁副本中执行一次。OpenWAM 两个模型各自指定 `BASE` 和 `OUT`。

```bash
export OPENWAM_ROOT="$SDK_WORK/openwam"
# 只在 Fast-WAM 环境执行下方代码块
prepare_fastwam_reader() (
  set -e
  local v3=/path/to/FastWAM-7faa7110
  local repo="$SDK_WORK/fastwam"
  mv "$repo/src/fastwam/datasets" "$repo/src/fastwam/datasets_legacy"
  ln -s "$v3/src/fastwam/datasets" "$repo/src/fastwam/datasets"
  ln -s "$v3/configs/data/libero_2cam_lerobot_v30.yaml" "$repo/configs/data/"
)
# Fast-WAM 首次准备时取消下一行注释
# prepare_fastwam_reader
export FASTWAM_ROOT="$SDK_WORK/fastwam"
export PYTHONPATH="$FASTWAM_ROOT/src:$OPENWAM_ROOT:$PYTHONPATH"
for i in 0 1 2; do
  python -m benchmarks.training.drivingsdk.wam "$BASE/performance/plan.json" "$OUT/$i" || break
done
```

### Cosmos3-Nano

按 [DROID 说明](../../../src/embodied/models/cosmos3_nano/README.md)准备原始数据、基座和环境变量。复用同一 DCP，补丁端使用 Transformers 4.57.3、huggingface_hub 0.36.0 和 LeRobot 0.4.0。先检查两步，再记录三轮。第一条命令只采集证据，执行成功不能证明精度一致。

```bash
export COSMOS_ROOT="$SDK_WORK/cosmos"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONPATH="$COSMOS_ROOT:$PYTHONPATH"
(
  set -e
  cd "$COSMOS_ROOT"
  python -m torch.distributed.run --standalone --nproc_per_node=8 -m benchmarks.training.drivingsdk.nano "$OUT/check" --check
  for i in 0 1 2; do
    python -m torch.distributed.run --standalone --nproc_per_node=8 -m benchmarks.training.drivingsdk.nano "$OUT/$i"
  done
)
```

## 3. 核对记录

```bash
python -m benchmarks.training.drivingsdk.report "$BASE" "$OUT" > "$OUT/report.json"
```

[对照程序](report.py)会重新验证双端基线、各轮计时和对应的工作量。补丁端三轮损失必须可重复。每轮 `runs` 保存窗口秒数与峰值分配字节数。`first_diff` 从 1 开始，`null` 表示这 60 步损失相同。`probe_match` 仅记录回放模型的终点抽样，其他路径为 `null`。记录不会被当成精度通过证明。更新面板时须核对补丁对应的原配方、数据来源和两端三轮计时。快照失配时重新运行并核对补丁结果。
