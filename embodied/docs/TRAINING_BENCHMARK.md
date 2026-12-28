# 具身模型与世界模型预训练、监督微调基准测试方案

2026-12-25 · 设计稿 · [开发任务表](IMPLEMENTATION_TASKS.md) · [整体架构](EMBODIED_RSI.md) · [验收协议](reference/ACCEPTANCE.md)

同一个模型在相同硬件和训练工作量下，换训练框架能节省多少时间和显存？收益来自取数、模型计算，还是分布式执行？先用同一份实验配置复跑不同实现，再逐项替换优化，保存可以重现的基线。

训练适配和性能优化覆盖具身模型与世界模型的 PT、SFT。每条基线绑定具体任务和配方。先与开源实现对齐训练精度，再核对该任务的效果，分开记录吞吐、步时和显存。纯视频预测核对固定条件下的预测损失和生成质量。输出动作的策略另做双端闭环评测。单侧调参和控制器试验用于排障，单独保存，不替换跨框架基线。

[现有入口与基线状态](../benchmarks/training/README.md)列出各模型已完成的对照。以 Cosmos3-Nano 为例，DROID 训练、LIBERO 动作微调和纯视觉生成分别登记。LIBERO 的成功率只属于动作微调。另有 [WorldTrainer 多卡对照](../benchmarks/training/README.md#多卡梯度断点与收敛对照)，核对梯度规约、断点重放和训练曲线。

**先检查评测本身。** 手工给出双相机窗口的帧序、补齐、动作槽位和归一化预期。正例包含只更新少量位置和参数改名，负例包含梯度翻转、冻结参数改写、非有限值和计时期漏更新。每次改动判定规则后，先跑[回归用例](../tests/ut/test_benchmark_integrity.py)，再用实际训练记录复核影响。日常诊断结果不能直接作为 Agent 的正式成绩。

## 一、模型与训练实现

| 训练负载 | 模型 | 外部参考 | 优先核对 |
| --- | --- | --- | --- |
| VLA | GR00T N1.7 | [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T)、[LeRobot](https://huggingface.co/docs/lerobot/groot)、[LoongForge](https://github.com/baidu-baige/LoongForge) | 动作掩码、有效坐标归约、优化器分组 |
| WAM | OpenWAM-α | [OpenWAM-Infra](https://github.com/OpenWAM-Official/OpenWAM) | 先对齐下游 SFT，再验证多源 PT 的采样比例、视频与动作目标 |
| VLA | π0.5 | [OpenPI](https://github.com/Physical-Intelligence/openpi)、[LeRobot](https://huggingface.co/docs/lerobot/pi05)、[DrivingSDK](https://github.com/Ascend/DrivingSDK/tree/master/model_examples/Pi-0.5)、LoongForge | 冻结骨干、动作专家和投影层、动作窗口归约 |
| WAM | FastWAM | [官方实现](https://github.com/yuantianyuan01/FastWAM)、[LeRobot](https://huggingface.co/docs/lerobot/fastwam)、LoongForge | 视频采样、双相机拼图、VAE 与文本编码缓存 |
| 多模态大脑 | [Qwen3-Omni-30B-A3B](https://github.com/QwenLM/Qwen3-Omni) | [ms-swift LoRA SFT](https://github.com/modelscope/ms-swift/blob/main/examples/models/qwen3_omni/transformers.sh) | 训练子模块、音视频采样、有效 token、MoE 负载和长序列 |
| 世界模型 | [Cosmos Predict](https://github.com/nvidia-cosmos/cosmos-predict2.5)、Cosmos3 世界预测任务 | 官方配方，按模型核对 LoongForge 支持 | 视频长度、分辨率、预测目标和时空并行 |

每个模型分别登记预训练（PT）、继续预训练、全参 SFT、部分参数 SFT 和 LoRA SFT。逐项核对模型版本、训练入口和实际设备支持。公开的微调示例只能证明相应微调路径。后续按配方覆盖情况评估 VeOmni、NeMo Automodel、Dexbotic，以及 OpenVLA、xVLA、DreamZero 和 LingBot-VA。

- **百度百舸 LoongForge** 重点参考 PyTorch 原生并行策略、取数和冻结编码器缓存。官方支持的 NVIDIA GPU、昆仑 XPU 结果分平台保存。昇腾适配通过前不参与同机排名。
- **[昇腾 DrivingSDK](https://github.com/Ascend/DrivingSDK)** 是世界模型和具身模型在昇腾上的训练迁移与性能优化参考。按具体模型核实训练入口、硬件与配方后再纳入对照。π0.5 实现基于 LeRobot 补丁。记录上游提交、补丁和依赖，保留只含必要迁移改动的可运行对照。若无法拆开迁移和优化，只报告组合收益。
- **LeRobot** 用于从原始样本独立构造训练参考。**ms-swift** 先核实 Qwen3-Omni 的 LoRA 路径，全参训练和 PT 单独登记。

## 二、一份配置如何跨框架复跑

基准工具放在项目的 `benchmarks/` 下，复用[作业接口](EMBODIED_RSI.md#job-contract)和单步反馈格式。项目内 Torch 与 Hyper 后端共享模型配方，Torch 可独立运行。外部实现通过独立进程调用原生训练入口，保留各自依赖环境。适配器只检查支持范围、生成原生配置、构造命令和读取指标。公共执行器管理设备、超时、日志、失败状态和报告。

以下为 π0.5 双卡部分参数微调的配置示意。正式运行前需要补齐权重、数据、统计文件的版本及实际可训练参数清单。

```yaml
model: pi05
stage: sft
finetune: expert_only
dataset: libero_spatial
seed: 42
hardware: {device: npu, devices: 2}
batch: {global: 2, micro: 1, accumulation: 1}
precision: {compute: fp32, reduce: fp32}
optimizer: {name: adamw, lr: 0.000025, betas: [0.9, 0.95], weight_decay: 0.01}
parallel: {strategy: ddp, data_parallel_size: 2}
measurement: {mode: end_to_end_online, warmup: 10, updates: 50, repeats: 3}
implementations: [torch, hyper, lerobot, driving_sdk_lerobot]
```

运行前生成逐项差异表。核对全局 batch 等于单个数据并行副本的 micro-batch × 数据并行度 × 累积步数。张量并行卡数不计入样本数。逐项检查权重、归一化统计、样本顺序、数据增强、窗口、可训练参数、损失归约、精度、裁剪、学习率调度、并行策略、重计算和编译选项。配置不支持时记录原因，缺少关键证据的结果不计算对齐加速比。

## 三、先验正确性，再测性能

1. **精度对照**。先由各实现独立处理同一批原始样本，对照窗口、掩码和监督计数。再重放处理后的 batch、噪声和时间步，按预先约定的精度容差检查分项 loss、梯度范数、参数更新、冻结参数和断点恢复。保存首个差异。
2. **性能对照**。预加载模式从约定的输入张量开始，注明是否含编码器。端到端在线模式从取数到优化器更新完成，覆盖解码、预处理和在线编码。缓存模式单列缓存字段、生成耗时和存储量。首次编译、初始化及保存 checkpoint 的时间另报。
3. **多卡扩展**。按资源选择 1、2、4、8 卡。固定全局 batch 测强扩展，固定每个数据并行副本的工作量测弱扩展。单卡放不下时，以最小可运行卡数为参考并标明卡数。
4. **单项优化**。从项目未优化配方出发，每轮只变更一个因素。修改具身配方时固定 Hyper 版本，修改通用能力时固定具身配方。必须同时变更时保留关闭新路径的对照，遵循[实验边界](../AGENTS.md)。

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

日常报告可用于定位差距。正式 RSI 验收沿用[独立验收协议](reference/ACCEPTANCE.md)，由评测端先核对官方语义 B0 和独立训练 B1，再用新项目通过验收的未优化实现冻结 B2。按 B2、候选、B2 顺序独立复测，质量达标后才计算端到端吞吐加速比。对输出动作的配方，开源参考端和 WorldTrainer 使用相同训练配置、观测处理、控制器与仿真初态，按预先约定的判据验收策略等价性。纯视频训练无需 LIBERO。强化学习、在线交互训练及真机部署不在本方案范围内。
