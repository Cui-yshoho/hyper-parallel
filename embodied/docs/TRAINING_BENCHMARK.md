# 具身模型与世界模型预训练、监督微调基准测试方案

2026-12-31 · 设计稿 · [开发任务表](IMPLEMENTATION_TASKS.md) · [整体架构](EMBODIED_RSI.md) · [验收协议](reference/ACCEPTANCE.md)

**按任务确定评测范围，再选择对照对象与指标。** 端到端训练从原始样本开始，固定输入对照从指定的张量边界开始。两者均可评价精度、耗时和显存。后端、算子、重计算和数据预取作为实验变量。

训练适配和性能优化覆盖具身模型与世界模型的 PT、SFT。每条基线绑定具体任务和配方。先与开源实现对齐训练精度，再核对该任务的效果，分开记录吞吐、步时和显存。纯视频预测核对固定条件下的预测损失和生成质量。输出动作的策略另做双端闭环评测。单侧调参和控制器试验用于排障，单独保存，不替换跨框架基线。

[当前实测](../benchmarks/training/README.md)按任务与实现版本登记。[模型解耦与性能复测](../benchmarks/training/MODELING.md)分别记录模型替换、常驻编码器、数据预取、分片与重计算、旋转位置编码的影响。性能计时排除诊断采集。Cosmos3-Nano DROID 已在无 NVIDIA Cosmos Framework 的候选环境完成[八卡独立对照](../benchmarks/training/README.md#nano-standalone)，参考端沿用原生运行记录。共享执行器结果仅供历史追溯。LIBERO 动作微调、视频生成和视频问答分别登记。

**先检查评测本身。** 手工给出双相机窗口的帧序、补齐、动作槽位和归一化预期。正例包含只更新少量位置和参数改名，负例包含梯度翻转、冻结参数改写、非有限值和计时期漏更新。每次改动判定规则后，先跑[回归用例](../tests/ut/test_benchmark_integrity.py)，再用实际训练记录复核影响。日常诊断结果不能直接作为 Agent 的正式成绩。

## 一、模型与训练实现

下表包含已有对照与候选参考。是否已跑通以[实测记录](../benchmarks/training/README.md)为准。

| 训练负载 | 模型 | 外部参考 | 优先核对 |
| --- | --- | --- | --- |
| VLA | GR00T N1.7 | [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T)、[LeRobot](https://huggingface.co/docs/lerobot/groot)、[LoongForge](https://github.com/baidu-baige/LoongForge) | 动作掩码、有效坐标归约、优化器分组 |
| WAM | OpenWAM-α | [OpenWAM-Infra](https://github.com/OpenWAM-Official/OpenWAM) | 先对齐下游 SFT，再验证多源 PT 的采样比例、视频与动作目标 |
| VLA | π0.5 | [OpenPI](https://github.com/Physical-Intelligence/openpi)、[LeRobot](https://huggingface.co/docs/lerobot/pi05)、[DrivingSDK](https://github.com/Ascend/DrivingSDK/tree/master/model_examples/Pi-0.5)、LoongForge | 冻结骨干、动作专家和投影层、动作窗口归约 |
| WAM | FastWAM | [官方实现](https://github.com/yuantianyuan01/FastWAM)、[LeRobot](https://huggingface.co/docs/lerobot/fastwam)、LoongForge | 视频采样、双相机拼图、VAE 与文本编码缓存 |
| 多模态大脑 | [Qwen3-Omni-30B-A3B](https://github.com/QwenLM/Qwen3-Omni) | [ms-swift LoRA SFT](https://github.com/modelscope/ms-swift/blob/main/examples/models/qwen3_omni/transformers.sh) | 训练子模块、音视频采样、有效 token、MoE 负载和长序列 |
| 纯视频 WM | [Cosmos3-Edge Generator](../src/embodied/models/cosmos3_generator_edge/README.md) | [NVIDIA Vision SFT](https://github.com/NVIDIA/cosmos-framework/blob/main/cosmos_framework/configs/base/experiment/sft/vision_sft_edge.py) 的 T2V 子任务，待对齐 | 文本、帧序、归一化、时空位置、噪声、视频目标 |
| WAM | Cosmos3-Edge、Nano | Edge 对照 OpenWAM，Nano 对照 NVIDIA DROID | 独立组批，分别检查视频与动作目标、分项损失和参数更新 |
| 视频理解 | [Edge / Nano Reasoner](../benchmarks/training/REASONER.md) | 按主干分别核对 VideoPhy-2 配方 | 文本标签、掩码、有效 token、学习率 |
| 动作条件 WM | Cosmos-Predict2.5 Bridge | NVIDIA 官方配方，候选 | 已知动作只作条件，核对视频预测 |

每个模型分别登记预训练（PT）、继续预训练、全参 SFT、部分参数 SFT 和 LoRA SFT。逐项核对模型版本、训练入口和实际设备支持。公开的微调示例只能证明相应微调路径。后续按配方覆盖情况评估 VeOmni、NeMo Automodel、Dexbotic，以及 OpenVLA、xVLA、DreamZero 和 LingBot-VA。

- **百度百舸 LoongForge** 重点参考 PyTorch 原生并行策略、取数和冻结编码器缓存。官方支持的 NVIDIA GPU、昆仑 XPU 结果分平台保存。昇腾适配通过前不参与同机排名。
- **[昇腾 DrivingSDK](https://github.com/Ascend/DrivingSDK)** 是世界模型和具身模型在昇腾上的训练迁移与性能优化参考。按具体模型核实训练入口、硬件与配方后再纳入对照。π0.5 实现基于 LeRobot 补丁。记录上游提交、补丁和依赖，保留只含必要迁移改动的可运行对照。若无法拆开迁移和优化，只报告组合收益。
- **LeRobot** 用于从原始样本独立构造训练参考。**ms-swift** 先核实 Qwen3-Omni 的 LoRA 路径，全参训练和 PT 单独登记。

## 二、一份配置如何跨框架复跑

**统一使用训练脚本。** 每个实现提供版本、环境、启动命令、配置与结果路径。官方和开源参考从各自仓库启动，保留原始入口和数据流程。WorldTrainer 使用项目入口。Agent 提交按相同要求在干净环境复跑。无需把上游完整训练工程复制进基准目录。

**当前实现。** [Runner](../benchmarks/training/runner.py) 启动独立的 [Worker](../benchmarks/training/worker.py)。[WAM 适配代码](../benchmarks/training/adapters/wan_native.py) 运行上游 `scripts/train.py`，[LeRobot 适配代码](../benchmarks/training/adapters/lerobot.py) 调用原生训练入口。Adapter 负责配置转换、必要补丁和观测，用户只需选择训练实现。当前 Runner 与 Worker 仍限定部分实现组合，接入任意外部脚本需要扩展。

| 现有入口 | 对照范围 | 示例 |
| --- | --- | --- |
| `--track native` | 端到端，各自从原始数据构造样本 | [Fast-WAM 配置](../benchmarks/training/configs/native/fastwam.yaml)中的 `fastwam` 与 `torch` 分别指上游脚本和 WorldTrainer 的 Torch 后端 |
| `--track reference` | 共用处理后输入，定位模型更新差异 | 复用相同预处理时，只能检查该边界之后的计算 |
| `--track backends` | 已有的后端特性对照，按实际输入边界归类 | 固定训练配方检查 Torch 与 Hyper 的梯度累积和断点恢复 |

**后续接入。** 先让 Runner 从实验配置读取入口和结果路径，保留现有采集逻辑。用一套外部脚本验证无需导入 WorldTrainer 即可复跑。设备补丁、随机控制和采集代码分别记录。改变损失、精度或更新规则的版本另列配方。只拿到吞吐日志时可展示原始性能，精度标为证据不足，不计算已验收加速比。

**独立性检查。** 独立进程仍可能调用同一处理器、损失函数或执行器。报告列出共享部分。对共用处理器手工核对双相机帧号、动作起点和补齐位，对共用损失用小样本核对分母。缺少独立依据时缩小结论范围。

**纯视频基线。** [已有 Diffusers 对照](../benchmarks/training/VIDEO.md)覆盖 100 段视频、短程续训与导出重载，两端共享 VAE、位置构造及主干。补充 NVIDIA 参考时，仅选文本条件 T2V，固定帧序、裁剪、噪声和时间步，复测视频损失、更新、有效帧吞吐与显存。生成质量用留出提示词另测。

<a name="model-step"></a>

### 模型训练前向与梯度验证

沿用固定输入和端到端两种对照。项目侧由 WorldTrainer 运行仓内模型，参考侧独立调用官方或可信开源实现。改造前的项目提交用于定位变化。保留原配方的训练量、容差与计时方法。

| 检查 | Fast-WAM 验收内容 |
| --- | --- |
| 固定输入 | 核对双相机帧序、条件帧、动作起点、补齐掩码、噪声与时间步。标明冻结编码器是否在回放范围内 |
| 前向与损失 | 对照视频、动作分项和加权总损失，检查监督范围和归约分母。总损失须连接训练分支 |
| 反向与更新 | 选取两个专家和状态投影均参与监督的样本。逐分支核对裁剪前梯度、参数变化及 Adam 状态。冻结编码器保持不变 |
| 多步与性能 | 复跑[既有 100 步对照](../benchmarks/training/README.md#fastwam-standalone)、续训和导出重载。计时轮独立读数，比较吞吐、步时和峰值显存 |

**Fast-WAM 单步实测。** [单步对照](../benchmarks/training/README.md#modeling)在两个独立进程中读取同一原始窗口，核对视频、编码结果、掩码、随机状态和分项损失。默认零容差下，`pre_clip` 记录视频输出头、动作输出头和状态投影在反向传播时的完整梯度摘要及 FP32 范数。指定非零容差时，本字段只比较参数名和范数。该检查限每次更新一次反向的单卡诊断。裁剪后仍按原协议抽检每个活跃参数的梯度、更新与 Adam 两阶矩。单步和轨迹检查共用冻结 VAE 的权重名映射，缺键或重名会中止对照。

**判定规则回归。** 在测试中仅将动作损失从计算图断开，保持前向数值不变。即使总损失一致，也应通过动作分支的梯度差异发现错误。[回归测试](../tests/ut/test_fastwam_standalone.py)用同一小型双专家执行正反例，正例仅将日志指标脱离计算图。按有效掩码和参考梯度判断，允许未参与当前任务的参数没有梯度。

其他任务沿用各自的训练目标。仅有推理参考时，单列可核对的前向输出、手工构造的监督样例和实际更新记录。缺少可比训练参考时，将跨框架训练精度标为证据不足。

运行前生成逐项差异表。核对全局 batch 等于单个数据并行副本的 micro-batch × 数据并行度 × 累积步数。张量并行卡数不计入样本数。逐项检查权重、归一化统计、样本顺序、数据增强、窗口、可训练参数、损失归约、精度、裁剪、学习率调度、并行策略、重计算和编译选项。配置不支持时记录原因，缺少关键证据的结果不计算对齐加速比。

## 三、先验正确性，再测性能

1. **精度对照**。先由各实现独立处理同一批原始样本，对照窗口、掩码和监督计数。再重放处理后的 batch、噪声和时间步，按预先约定的精度容差检查分项 loss、梯度范数、参数更新、冻结参数和断点恢复。保存首个差异。
2. **性能对照**。预加载模式从约定的输入张量开始，注明是否含编码器。端到端在线模式从取数到优化器更新完成，覆盖解码、预处理和在线编码。缓存模式单列缓存字段、生成耗时和存储量。首次编译、初始化及保存 checkpoint 的时间另报。
3. **多卡扩展**。按资源选择 1、2、4、8 卡。固定全局 batch 测强扩展，固定每个数据并行副本的工作量测弱扩展。单卡放不下时，以最小可运行卡数为参考并标明卡数。
4. **单项优化**。从项目未优化配方出发，每轮只变更一个因素。修改具身配方时固定 Hyper 版本，修改通用能力时固定具身配方。必须同时变更时保留关闭新路径的对照，遵循[实验边界](../AGENTS.md)。

<a name="component-change"></a>

### 替换模型组件时如何验证

用替换前的提交定位改动影响，用官方或可信开源实现核对训练语义。保留两端版本、权重映射、共享组件和生效配置，无需长期维护两套模型代码。

1. **固定输入定位差异。** 每次替换一个组件。以 Fast-WAM 为例，固定双相机窗口、动作、掩码、噪声和时间步，按预先标定的容差分别检查视频与动作损失、梯度和多步参数变化。结构变化时按权重映射比较。
2. **端到端确认收益。** 从原始数据独立运行，核对有效监督量、续训与导出重载。另起计时轮比较吞吐和峰值显存。若目标是解除源码目录依赖，另在改变安装位置的环境复跑，单独报告兼容性结果。

### 计时与报告

建议初始预热 10 次更新，测量 50 次，独立重复 3 轮。先检查预热后是否稳定。各卡在窗口开始前完成设备同步并对齐起点，在窗口结束时等待设备完成，取各卡窗口耗时最大值。全局吞吐等于实际处理的全局样本数除以该耗时。逐步统计取各步最慢卡耗时，报告 P50、P95，并注明计时方式和额外同步开销。

每轮记录全局与单卡吞吐、各卡峰值已分配和预留显存的最大值、取数等待与编码耗时。各轮报告中位数及范围。按任务补充有效动作步、视频帧或有效 token 每秒处理量。扩展效率等于吞吐提升倍数除以卡数增幅倍数。跨模型只展示资源需求与单位工作量成本。

## 四、如何保存基线

| 对照 | 固定条件 | 结果用途 |
| --- | --- | --- |
| 官方默认 | 保留上游配方并列出差异 | 了解默认训练成本 |
| 同配置 | 同硬件、同数据、同训练语义、同并行策略和计时范围 | 计算框架间吞吐比，定位额外开销 |
| 分别优化 | 同资源预算、训练目标、有效工作量与质量门槛 | 比较各自可达到的性能，注明优化组合 |

每次运行保存项目与 Hyper 提交、实际导入路径、外部实现版本、补丁、软硬件环境、权重与数据清单、原始及生效配置、复跑命令、训练日志、逐步 `metrics.jsonl`、汇总 `summary.json` 和对比报告。失败、超时、显存不足和未支持分别记录。按模型、训练阶段、硬件、工作量和协议版本查找历史基线。先通过重复实验标定波动，再制定回退阈值，复核后更新基线。

日常报告用于定位差距。Embodied Infra Bench 的[独立验收](reference/ACCEPTANCE.md)先核对训练语义，再冻结已通过检查的基线。按基线、候选、基线顺序独立复测，质量达标后计算端到端加速比。动作策略使用相同控制器与仿真初态配对评测。纯视频训练单独评价生成质量。
