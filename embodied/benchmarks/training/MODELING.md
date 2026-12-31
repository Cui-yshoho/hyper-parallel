# 模型解耦与训练性能复测 · 2026-12-31

[训练基准](README.md) · [原始基线](README.md#modeling) · [对比面板](EmbodiedBench.html) · [模型边界](../../docs/EMBODIED_RSI.md#models)

## 仓内主干与独立数据读取

改造前固定为 `d7223a1e`，改造后使用本次提交的训练代码。按 [VeOmni 的 Qwen3-VL 组织方式](https://github.com/ByteDance-Seed/VeOmni/blob/4aea3e00d0dfae436414ea6959e897d89d1c9943/veomni/models/transformers/qwen3_vl/modeling_qwen3_vl.py)保留上游配置、权重键和训练输出。模型主体、注意力、前向与损失在具身仓维护。以下文件是修改计算路径的入口。

| 任务 | 代码与计算范围 |
|---|---|
| GR00T、Nano Reasoner | [Qwen3-VL](../../src/embodied/models/modeling_qwen3_vl.py) 负责视觉分块、DeepStack、语言层与 logits。GR00T 直接取指定层归一化前的结果。Isaac 采用原始 CPU 插值和 FP32 位置相加。Nano 保留视频掩码、回答损失和分层 FSDP2 |
| π0.5、Edge Reasoner | [SigLIP 与 SigLIP2](../../src/embodied/models/modeling_siglip.py) 共享编码层，分别接受整幅图像和动态分辨率图像块。[PaliGemma 与 Gemma](../../src/embodied/models/pi05/modeling_gemma.py) 组织双流联合注意力、时间条件归一化和动作推理缓存 |
| Edge WAM、Edge Generator | [Cosmos3 MoT](../../src/embodied/models/modeling_cosmos3.py) 共享文本与生成层权重布局。联合训练使用动作条件路径，文生视频使用打包后的潜变量。复用 Diffusers 的旋转位置编码、VAE 与打包工具 |
| Fast-WAM、OpenWAM-α、Nano DROID | 沿用仓内 [Wan 双专家](../../src/embodied/models/fastwam/dit.py)、[联合流匹配](../../src/embodied/models/openwam_alpha/flow.py) 和 [Nano 网络](../../src/embodied/models/cosmos3_nano/network.py)。与 VLA 共用 [PyArrow 和 PyAV 读取器](../../src/embodied/data/lerobot_v3.py) |

候选训练环境移除 LeRobot、OpenPI、Isaac-GR00T、FastWAM、OpenWAM 和 Cosmos Framework。轨迹读取使用 PyArrow 21.0.0 和 PyAV 15.1.0，其余版本沿用下文。仿真和外部参考各用独立环境。真实数据按五种窗口各抽查七处，原始字段、任务、张量及类型一致。共享存储上 OpenWAM 的部分视频返回失效文件句柄，抽查使用基准计划中的 Spatial 窗口，未改动训练计划。该检查不覆盖全库所有视频。

从旧版第 1 步断点继续到第 2 步，按已有前缀转换后，π0.5 的 813 项模型状态和 624 项优化器张量、GR00T 的 1,031 和 1,611 项全部与连续运行一致。另核对窗口、随机状态、逐步指标和导出重载。π0.5 的第 96 个观测可生成 `[1, 50, 7]` 动作。

### 本轮实测

在两个工作树的 `embodied/` 下分别执行[统一入口](README.md)，按模型拆分输出目录。例如 `python -m benchmarks.training --models groot --output outputs/after-groot`。每组核对 100 步，再预热 10 步、计时 50 步、重复 3 轮。两个阶段各自重测参考端。表中吞吐单位为样本/秒，取三轮中位数。变化按 WorldTrainer 改造后相对改造前计算，显存为每卡分配峰值。独立任务并行执行，共享主机和存储。三轮波动及并发负载都会影响测量，不能据此将差异归因于某个算子。

| 模型 | 对照路径 | 原参考 | 改造前 | 复测参考 | 改造后 | 变化 | 前 / 后 GiB |
|---|---|---:|---:|---:|---:|---:|---:|
| groot | native | 1.710 | 2.728 | 1.726 | 2.545 | -6.7% | 30.95 / 30.95 |
| groot | official | 2.851 | 2.817 | 2.810 | 2.950 | +4.7% | 30.95 / 30.95 |
| pi05 | native | 2.202 | 3.654 | 1.998 | 3.650 | -0.1% | 22.44 / 22.44 |
| pi05 | official | 2.889 | 3.749 | 2.918 | 3.703 | -1.2% | 22.44 / 22.44 |
| openwam_alpha | native | 0.329 | 0.457 | 0.331 | 0.462 | +1.0% | 56.97 / 56.97 |
| fastwam | native | 0.525 | 0.612 | 0.530 | 0.595 | -2.7% | 56.97 / 56.97 |
| cosmos3_edge | native | 1.299 | 1.483 | 1.344 | 1.434 | -3.3% | 15.32 / 15.32 |
| cosmos3_nano | independent | 2.488 | 3.125 | 2.564 | 3.091 | -1.1% | 25.03 / 25.03 |
| cosmos3_nano | reference | 2.579 | 2.507 | 2.525 | 2.485 | -0.9% | 30.23 / 30.23 |
| cosmos3_reasoner_edge | reference | 0.696 | 0.764 | 0.696 | 0.765 | +0.1% | 34.51 / 34.51 |
| cosmos3_reasoner_nano | reference | 3.294 | 3.297 | 3.274 | 3.389 | +2.8% | 36.33 / 36.33 |
| cosmos3_generator_edge | reference | 0.987 | 1.022 | 0.982 | 0.969 | -5.2% | 31.23 / 31.23 |

**12 组都通过了 100 步精度检查。** 九项独立训练中，八项改造后吞吐高于同轮参考端。Edge Generator 为 0.969 样本/秒，略低于 Diffusers 的 0.982。相对改造前，GR00T 在线训练下降 6.7%，Isaac 输入回放提高 4.7%。两种口径的处理范围和数值配方不同，需分别看待。所有任务的峰值显存在表中精度下保持不变。

按相同模型和路径比较两版 WorldTrainer，五项在线训练与两项回放逐步核对输入、训练指标、梯度和参数抽检以及终点权重摘要。两项 DROID 各核对八卡共 800 条逐步记录。视频任务核对样本、输入摘要、监督量、损失、学习率和梯度范数，前后记录一致。各次运行的计时和显存单独统计。

原生训练、官方输入回放与共享执行器分别验收。模型输入回放使用同一批处理结果，不包含官方数据加载。视频生成使用 Diffusers 组件复现的训练目标。短程损失和更新检查不代表长期收敛，未重跑策略成功率。历史三方数据仍绑定原始参考值和 WorldTrainer 计时记录。

## 上一轮模型解耦与调优

基于 `c96aa69b`。π0.5 和 GR00T 从原始 LIBERO 轨迹独立训练，候选环境移除 `lerobot.policies`、`lerobot.scripts` 和上游模型仓。保留 LeRobot Dataset 及其依赖、Transformers 5.22.2 和 Diffusers 0.37.0。Edge WAM 和 Edge Generator 使用 Diffusers `6ad35739`，两个 Reasoner 使用 Transformers 4.57.1。仿真、开源端训练和官方输入回放各用对应的参考环境。

## 结论与范围

OpenWAM-α 的差距主要来自每个微批搬运冻结权重，以及 BF16 旋转位置编码走了 AI CPU 复数计算。常驻编码器、双进程预取和补偿旋转依次将吞吐从 0.235 提高至 0.340、0.352 和 0.440 样本/秒。常驻配置额外使用 10.90 GiB，按显存预算开启。π0.5 和 GR00T 单独替换模型后吞吐变化较小，主要收益来自预取。

本轮重新计时五项单卡在线训练和两项官方输入回放。设备为 Ascend 910，CANN 9.1.0、PyTorch 2.10.0、torch_npu 2.10.0.post7，种子 42，全局与单卡 batch 均为 1，每次更新使用一个窗口。每轮从同一基座启动，预热 10 步，计时 50 步，重复三轮。报告吞吐中位数和各轮最大分配显存。不同进程可能共享主机、存储，三轮不足以区分小幅波动。其余四项只采集诊断数据，面板沿用上轮通过验收的记录。

| 任务 | 对照范围 | 参考 / 仓内（样本/秒） | 仓内毫秒/步 | 仓内峰值 GiB |
|---|---|---:|---:|---:|
| OpenWAM-α | OpenWAM 双专家 | 0.332 / 0.440 | 2273.9 | 56.97 |
| Fast-WAM | FastWAM 双专家 | 0.523 / 0.628 | 1592.6 | 56.97 |
| Cosmos3-Edge | OpenWAM 单系统联合训练 | 1.289 / 1.423 | 702.6 | 15.32 |
| π0.5 | LeRobot 独立取数，7 维动作 | 2.106 / 3.657 | 273.4 | 22.44 |
| GR00T N1.7 | LeRobot 独立取数 | 1.782 / 2.663 | 375.5 | 30.95 |
| π0.5 | OpenPI `215abfb2`，32 维输入回放 | 2.762 / 3.761 | 265.9 | 22.44 |
| GR00T N1.7 | Isaac-GR00T `83485ee4`，输入回放 | 2.725 / 2.695 | 371.0 | 30.95 |

- **在线训练。** 参考端为 LeRobot `b07adcc5`、OpenWAM `74457862`、FastWAM `7faa7110`。候选从原始窗口取数。保留原计划的受控学习率、空间任务采样计划和确定性设置，逐步核对 100 次更新。五项最大绝对损失差均为 0，梯度、参数更新及 Adam 状态抽检和第 100 步完整权重校验通过。`atol=rtol=0`，`sampled_match` 表示上述检查范围。保留历史参考轨迹，π0.5、GR00T 和 α 重新计时参考端，Fast-WAM 和 Edge 复核上轮相同参考端的计时。调优选项仅作用于候选端。
- **官方模型。** 共享预处理结果，独立执行模型、反向与更新。两组分别通过 100 步零容差检查和终点权重核对，各覆盖 208 和 537 个训练参数张量。该结论不覆盖官方数据加载或完整训练脚本。GR00T 的回放吞吐比 Isaac 低约 1.1%。
- **验收边界。** [DrivingSDK](drivingsdk/README.md) 使用独立补丁与版本，仅列性能参考。未复测长期收敛或 LIBERO 回合。旧版的双端 18/100 仅适用于当时的八卡 GR00T 配方。视频生成和问答不评价动作成功率。

## 分项实验

下表按同一模型逐行增加变量，百分比相对上一行。每个配置单独通过 100 步检查。预取统一设为 `num_workers=2, prefetch_factor=1`。Fast-WAM 上轮已常驻文本编码器并预取。

| 模型与新增变量 | 三次 50 步计时（秒） | 样本/秒 | 相邻变化 |
|---|---|---:|---:|
| OpenWAM-α 原配置 | 212.787 / 207.155 / 216.363 | 0.235 | — |
| 常驻文本编码器和 VAE | 146.967 / 160.358 / 147.274 | 0.340 | +44.5% |
| 加预取 | 141.882 / 150.291 / 141.258 | 0.352 | +3.8% |
| 加补偿 RoPE | 111.282 / 114.765 / 113.693 | 0.440 | +24.8% |
| Fast-WAM 原配置 | 95.737 / 94.468 / 98.083 | 0.522 | — |
| 加补偿 RoPE | 75.519 / 79.628 / 85.951 | 0.628 | +20.2% |
| Edge WAM 原配置 | 39.065 / 40.403 / 40.586 | 1.238 | — |
| 加预取 | 35.220 / 32.119 / 35.132 | 1.423 | +15.0% |
| π0.5 原配置 | 23.224 / 23.089 / 23.450 | 2.153 | — |
| 仓内模型与处理器 | 23.588 / 22.962 / 23.259 | 2.150 | −0.2% |
| 加预取 | 13.598 / 13.672 / 13.783 | 3.657 | +70.1% |
| GR00T 原配置 | 28.350 / 28.166 / 29.603 | 1.764 | — |
| 仓内模型与处理器 | 28.128 / 27.182 / 27.592 | 1.812 | +2.7% |
| 加预取 | 18.932 / 17.898 / 18.775 | 2.663 | +47.0% |

## 模型与框架回归

[π0.5](../../src/embodied/models/pi05/README.md) 自行实现前后缀联合注意力、动作专家、预处理和动作积分。[GR00T](../../src/embodied/models/groot_n17/README.md) 用 Qwen3-VL 冻结主干，仓内处理多相机图像、动作掩码、状态和 DiT。两端保留原权重键和优化器参数顺序的映射。在窗口 0、96、812 核对两版预处理和随机状态。固定输入动作分别为 `[1,50,7]` 和 `[1,40,7]`，最大绝对差为 0。另用 LeRobot 和仓内入口重载新导出，动作一致。GR00T 导出仍引用本地处理器资产。另用两种运行时在 NPU 上重载同一个 GR00T 初始权重导出，设置 16 步执行长度。40 个留出位置各采样一次，输入摘要、有效坐标数、损失、动作 MAE 和夹爪判定逐项一致。π0.5 的第 96 个窗口含 14 个有效动作步。

- **旧训练恢复。** 从上一版第 1 步完整断点续训到第 2 步，对照原版连续两步。π0.5 的 813 项模型状态和 624 项优化器张量、GR00T 的 1,031 和 1,611 项均一致。同步核对 Python、NumPy、Torch 和设备随机状态。
- **职责。** DataPipeline 负责窗口与预取，配方决定有效监督量，WorldTrainer 保持原有跨卡加权、累积、裁剪和更新顺序。模型通过 `fsdp_units()` 声明层边界。两种后端均排除冻结参数。重计算使用非重入模式并保留随机状态。
- **双卡短测。** 固定窗口和随机种子，每种配置运行两次更新。分块与分块加重计算逐卡核对完整模型、优化器张量及 Torch 和设备随机状态。两个后端各自一致，两个后端的分块结果也一致。Torch 整体分片与分块的 GR00T 一致。π0.5 两步损失相同，但第 2 步梯度范数相差 2.38×10⁻⁷，权重最大绝对差 9.54×10⁻⁷，优化器最大差 8.27×10⁻⁹。保留根模块分片默认值，分块试验不计入零容差基线。

| 训练日志峰值 GiB | Torch 根模块 | Torch 分块 | Torch 分块和重计算 | Hyper 分块 | Hyper 分块和重计算 |
|---|---:|---:|---:|---:|---:|
| π0.5 | 23.24 | 21.73 | 16.57 | 21.64 | 16.57 |
| GR00T | 32.86 | 23.60 | 23.39 | 23.60 | 23.23 |

## 九项任务的设备侧诊断

在原 Benchmark worker 内单独采集第 4–8 步的 NPU Event 区间均值，第 9 步采集 rank 0 的 CPU/NPU trace。下表单位为毫秒。单步取各卡最大值，分段为 rank 0 当前流的区间，包含该流等待主机提交的时间。异步工作可以重叠，另有归约、同步和指标计算，分段之和不代表步时。诊断数据不计入面板。

| 模型与诊断配置 | 单步 | 取数组批 | 前向 | 反向 | 裁剪 | 优化器 |
|---|---:|---:|---:|---:|---:|---:|
| OpenWAM-α 原配置 | 4055 | 1358 | 667 | 1450 | 54 | 511 |
| α 常驻文本和 VAE | 2895 | 244 | 664 | 1455 | 54 | 464 |
| α 常驻、预取、补偿 RoPE | 2146 | 162 | 433 | 976 | 87 | 473 |
| Fast-WAM 原配置 | 1889 | 126 | 522 | 702 | 54 | 471 |
| Fast-WAM 补偿 RoPE | 1775 | 152 | 429 | 565 | 82 | 524 |
| π0.5 预取 | 271 | 6 | 115 | 100 | 8 | 37 |
| GR00T 预取 | 364 | 12 | 124 | 75 | 27 | 119 |
| Edge WAM 原配置 | 897 | 419 | 116 | 240 | 28 | 87 |
| Nano DROID，8 卡 | 2571 | 910 | 431 | 1099 | 26 | 47 |
| Edge Generator | 1086 | 200 | 229 | 539 | 22 | 90 |
| Edge Reasoner | 1458 | 301 | 438 | 548 | 23 | 142 |
| Nano Reasoner，8 卡 | 2462 | 239 | 662 | 1243 | 41 | 129 |

**搬运与读取。** α 原配置 150 个计时步中，主机记录的数据等待均值 1538.5 ms，纯读取 91.6 ms。文本编码器上卡和卸载分别为 267.7 和 807.3 ms，VAE 分别为 87.8 和 123.6 ms。先常驻权重再测预取，避免将编码器迁移算成解码开销。常驻没有跳过在线编码，也没有缓存训练样本。

**旋转位置编码。** α 原配置单次 trace 中，复数乘法和两类 AI CPU 转换累计约 1700 ms，Fast-WAM 约 924 ms。核函数累计时间可以重叠。直接改为 FP32 实数运算或融合旋转时，`[1,1024,3072]` 的 BF16 测例分别有 79 个输出和 88 个梯度元素发生变化。新[旋转实现](../../src/embodied/models/wan/rotary.py)按窗口拆分频率表的高低位，在 FP32 加法时补偿舍入，反向使用共轭旋转。四组随机张量前反向均与原实现一致，两项训练通过 100 步对照。仅在 NPU BF16 路径启用，其他设备和精度保留复数路径。这些测试不能保证任意浮点输入都逐位相同。

**下一步。** GR00T 和两套 WAM 的优化器耗时值得单独测量。Nano DROID 先拆解多相机读取和 VAE，Nano Reasoner 先用时间线核实 AllGather 和 ReduceScatter 与计算的重叠。两个单卡视频任务以反向耗时为主。尚无证据支持统一启用异步 H2D、图编译或更改规约精度，维持原设置。

## 复跑

进入 `embodied/`，按[上手说明](../../QUICKSTART.md)准备资产。`REF_PYTHON` 指向相应参考环境的 Python，候选环境先确认无法导入 LeRobot Policy。各条命令使用新目录。Edge WAM 在其对应的 Diffusers 环境单独执行。

```bash
python -c 'from importlib.util import find_spec; assert find_spec("lerobot.policies") is None'
python -m benchmarks.training.suite --device npu --spatial --models pi05 groot \
  --reference-python "$REF_PYTHON" --loader '{num_workers: 2, prefetch_factor: 1}' --output outputs/vla
python -m benchmarks.training.suite --device npu --spatial --models openwam_alpha \
  --reference-python "$REF_PYTHON" --resident-encoders text_encoder vae \
  --loader '{num_workers: 2, prefetch_factor: 1}' --output outputs/alpha
python -m benchmarks.training.suite --device npu --spatial --models fastwam \
  --reference-python "$REF_PYTHON" --resident-encoders text_encoder \
  --loader '{num_workers: 2, prefetch_factor: 1}' --output outputs/fast
python -m benchmarks.training.suite --device npu --spatial --models cosmos3_edge \
  --reference-python "$REF_PYTHON" --loader '{num_workers: 2, prefetch_factor: 1}' --output outputs/edge
```

独立分析日常训练时，[诊断入口](profile_npu.py)沿用 `embodied.train` 参数，输出 `events-<rank>.jsonl` 和 `trace/`。单独使用诊断命令时由训练配方决定样本顺序。正式对照使用上面的 suite 固定计划。双卡复测按需切换 `--backend torch` 和 `--backend hyper`，去掉重计算开关测分块，再去掉分块开关测根模块。

```bash
python -m benchmarks.training.profile_npu pi05 --device npu --steps 9 --no-export --save-every 0 \
  --set loader.num_workers=2 --set loader.prefetch_factor=1 --output-dir outputs/pi05-profile
torchrun --standalone --nproc-per-node=2 -m embodied.train groot_n17 --backend torch \
  --steps 2 --save-every 2 --set model_args.shard_blocks=true \
  --set model_args.activation_checkpointing=true --output-dir outputs/groot-blocks
```
