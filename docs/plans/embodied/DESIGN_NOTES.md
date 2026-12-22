# 具身训练技术对照与实验设计

具身模型训练对 AI Infra 提出四类需求：时空异构数据协同并行、异构子模型协同并行、超长序列并行和混合注意力并行。本文从公开实验出发，对照 HyperParallel 的模型配方与上游 RSI 控制器，提出具身训练的优化方案和评测方法。

[1 技术洞察](#公开实验与性能瓶颈) · [2 模型、数据与训练生态](#具身模型与并行依赖) · [3 框架总体设计](#数据处理与一致性检查) · [4 具身训练 RSI](#任务配置与调优流程)

<a name="公开实验与性能瓶颈"></a>

## 1 具身训练 AI Infra 技术洞察

| 训练场景 | 性能瓶颈 | AI Infra 能力需求 |
| --- | --- | --- |
| 多模态轨迹与多视角视频 | 采样频率不同，预处理开销和各卡负载差异大 | 时空联合切分、预处理与训练重叠、跨卡动态组批 |
| 视频与动作联合训练 | 分支耗时不均，动作预测依赖多层视频特征 | 分支独立分片与跨层通信调度 |
| 长时间窗口与多传感器联合建模 | 单个片段可达百万级序列长度 | 上下文并行与参数分片协同 |
| 视频与动作混合注意力 | 不同位置可读取的特征范围不同，等长切分可能造成负载不均 | 按有效计算量切分、按特征依赖通信 |

<a name="异构数据处理与跨卡负载均衡"></a>

### 1.1 异构数据处理与跨卡负载均衡

<a name="传感器时间对齐"></a>

#### 1.1.1 传感器时间对齐

[Praxis-1](https://arxiv.org/html/2612.04352v1#S2.SS5) 将多路图像缩放拼接，对机器人起始位姿逐维标准化。机械臂动作相对起始位姿表示，夹爪指令保留绝对值。

![相机与激光雷达采用不同时间采样率，橙色虚线标出共同时间点](figures/cosmos3-sensors-fig19.png)

*图 1　相机与激光雷达的采样时间线 · [Cosmos Sim，图 19](https://research.nvidia.com/labs/cosmos-lab/cosmos-simulation/technical-report.pdf#page=45)*

相机视频从 30 帧/秒压缩为每秒 7.5 个特征时间点，雷达保留每秒 10 次扫描。沿图中 **0.4 秒** 的橙线看，相机特征 C₃ 对应雷达扫描 L₄。

**时间对齐**　按统一时间窗口切分轨迹，保留各模态的采样频率和时间戳，确保画面、状态与动作对应同一段运动。

<a name="多视角视频预处理"></a>

#### 1.1.2 多视角视频预处理

LoongForge 将 Cosmos 3 的[三视角图像增强、缩放和拼接](https://github.com/baidu-baige/LoongForge/blob/22cf0d11b63ae96597d90f76de46afcb9b30f35b/loongforge/data/embodied/cosmos3/transforms/cosmos3_preprocessor.py#L85-L98)等计算密集操作从 CPU 移至 GPU。

![LoongForge 图 A16：取批阶段占训练步时的比例从 45% 降至 5%](https://arxiv.org/html/2611.25460v1/fig_cosmos3_preprocessing.svg)

*图 2　预处理位置对取批耗时的影响 · [LoongForge，图 A16](https://arxiv.org/html/2611.25460v1#A1.F16)*

取批占训练步时的比例从 **45% 降至 5%**。

**预处理加速**　支持在 CPU 与加速器之间分配视频处理任务，让下一批画面的预处理与当前批训练重叠。

<a name="跨卡组批与负载均衡"></a>

#### 1.1.3 跨卡组批与负载均衡

左图中，处理图像的卡要等处理视频的卡。右图第 4 步，四张卡各取一段不同的 720p 视频。

![四卡组批对照，优化前每步混合不同负载，优化后每步处理同类数据](figures/cosmos3-batch-comparison.svg)

*图 3a　同一批样本的两种分配方式（示意）。每行是一个训练步，颜色代表数据类型，字母区分同类样本。*

![Cosmos 3 图 12，各数据流独立预取，各卡同步选择数据流](figures/cosmos3-loader-fig12.png)

*图 3b　[Cosmos 3，图 12](https://arxiv.org/pdf/2606.02800v4#page=38)　各数据流独立预取，各卡同步选择数据流并在本地采样组批。*

相比各卡独立选择数据流，跨卡同步选择使 Cosmos 3 的[端到端训练吞吐提高 **54%**](https://arxiv.org/pdf/2606.02800v4#page=39)。

**负载均衡**　根据模态、分辨率和序列长度估算计算量，协调各卡选取数据和动态组批。

**结论：多视角视频、机器人状态与动作轨迹的采样频率和处理开销不同，具身训练需要支持跨模态时间对齐、并行预处理与跨卡负载均衡。**

<a name="异构子模型的分片与设备分配"></a>

<a name="12-异构子模型的分片与设备分配"></a>

### 1.2 异构子模型协同并行

<a name="大小脑架构与计算负载差异"></a>

#### 1.2.1 训练特点：分支负载与跨层依赖

“大脑”理解场景或预测画面，“小脑”根据主干特征生成动作。两者的参数量相差很大，训练耗时却未必相差同样的倍数。

| 模型 | 主干（大脑） | 动作专家（小脑） | 主干与动作专家参数量之比 |
| --- | --- | --- | ---: |
| [π₀，第 5 页](https://arxiv.org/pdf/2410.24164#page=5) | 视觉语言模型 3B | 300M | 约 10 倍 |
| [Praxis-1，表 14](https://arxiv.org/html/2612.04352v1#A2.T14) | 视频主干 26.9B | 314M | 约 86 倍 |

Praxis-1 的动作专家只占两分支总参数量的 **1.15%**，却占[单步训练时间的约 **13%**](https://arxiv.org/pdf/2612.04352v1#page=32)。按参数量比例分卡会低估动作分支的负载。

![Praxis-1 图 1，视频编码器与动作专家之间的特征连接](figures/praxis-1-fig1.png)

*图 4　[Praxis-1](https://arxiv.org/pdf/2612.04352v1#page=5) 的动作专家读取视频编码器中 8 层的特征。分卡后需传输前向特征。动作损失参与主干更新时，还需回传对应梯度。*

<a name="分片边界与参数预取"></a>
<a name="梯度累积与同步频率"></a>
<a name="参数分片与通信调度"></a>

#### 1.2.2 公开实践：参数分片与通信调度

| 训练案例 | 并行策略 | 显存与通信开销 |
| --- | --- | --- |
| [π₀](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/training/sharding.py#L49-L100) | 两个分支按同一规则切分大矩阵，小于 4 MiB 的张量在各卡保留副本 | 小张量无需跨卡聚合 |
| [LingBot-VLA 2.0](https://github.com/Robbyant/lingbot-vla-v2/blob/be969b8fd117fb70550c5d4bf4bc328211b5b1b6/configs/vla/robotwin/robotwin.yaml#L29-L54) | [语言模型](https://github.com/Robbyant/lingbot-vla-v2/blob/be969b8fd117fb70550c5d4bf4bc328211b5b1b6/lingbotvla/distributed/torch_parallelize.py#L340-L366)和[动作专家](https://github.com/Robbyant/lingbot-vla-v2/blob/be969b8fd117fb70550c5d4bf4bc328211b5b1b6/lingbotvla/distributed/torch_parallelize.py#L262-L291)均采用全分片数据并行（FSDP2），按层分片 | [前向后保留完整参数](https://github.com/Robbyant/lingbot-vla-v2/blob/be969b8fd117fb70550c5d4bf4bc328211b5b1b6/lingbotvla/distributed/torch_parallelize.py#L203-L237)，占用更多显存，反向时省去一次聚合 |
| [Praxis-1](https://arxiv.org/pdf/2612.04352v1#page=32) | 视频主干采用混合分片数据并行（HSDP），动作专家单独分片，规模未披露 | 结合跨层通信重排等优化，每个训练进程比 FSDP2 基线少用 **5.7 GB** 显存 |

![Praxis-1 表 11 第二阶段，末行为延迟跨副本梯度同步的独立对照](figures/praxis-1-table11-stage2.png)

*图 5　[Praxis-1 表 11](https://arxiv.org/html/2612.04352v1#S10.T11)末行单独测试梯度同步。32 张 H100 上，两个副本每次参数更新前只同步一次梯度，训练吞吐提高 **6%**。*

<a name="异构设备分配"></a>

**结论：具身训练需要按子模型配置分片策略，按实际负载分配算力，并根据跨层依赖调度计算与通信。**

<a name="世界模型的训练窗口与序列规模"></a>

<a name="13-世界模型的训练窗口与序列规模"></a>

<a name="时空长序列并行"></a>

### 1.3 时空长序列并行

#### 1.3.1 训练特点：多视角与多传感器输入

延长时间窗口会增加帧数，多路相机和雷达还会增加同一时刻的观测量。下表对比机器人操作和驾驶训练的序列规模。

| 训练任务 | 输入窗口 | 规模与统计口径 |
| --- | --- | --- |
| [Praxis-1](https://arxiv.org/html/2612.04352v1#S2.SS2) | [DROID、ABC-130K 等](https://arxiv.org/html/2612.04352v1#S3.SS2)，每个窗口 [93 帧](https://arxiv.org/html/2612.04352v1#A2.T14)，分 4 段预测 | 单样本约 **12.4K**，含干净历史与加噪目标 |
| [Cosmos 3 视频预训练](https://arxiv.org/pdf/2606.02800v4#page=28) | 256p、480p 最长 400 帧，720p 最长 300 帧 | 多片段打包预算 **74K** |
| [Cosmos3-Nano-Sim-Auto](https://research.nvidia.com/labs/cosmos-lab/cosmos-simulation/technical-report.pdf#page=48) | 7 路 720p 视频各 397 帧、133 次雷达扫描及控制信息 | [单片段约 13.2 秒](https://research.nvidia.com/labs/cosmos-lab/cosmos-simulation/technical-report.pdf#page=96)，加入文本前约 **1.53M** |

长度以 token 为单位，单样本长度和打包预算分开统计。[双臂操作训练](https://research.nvidia.com/labs/cosmos-lab/cosmos-simulation/technical-report.pdf#page=24)的窗口最长 901 帧，编码方式不同，不能直接按帧数换算序列长度。

#### 1.3.2 公开实践：序列切分与参数分片

Cosmos 的[多传感器驾驶训练](https://research.nvidia.com/labs/cosmos-lab/cosmos-simulation/technical-report.pdf#page=96)同时使用两种切分方式。32 路上下文并行（CP）将一个长样本拆到多卡计算，64 路 FSDP 分摊参数、梯度与优化器状态。两组设备有重叠。

**结论：具身训练的单样本长度覆盖 10K～1M 级，训练系统需要支持上下文并行与参数分片协同。**

<a name="混合注意力并行"></a>

<a name="14-视频与动作的混合注意力并行"></a>

### 1.4 混合注意力并行

#### 1.4.1 训练特点：视频与动作的可见范围

视频与动作分支之间的通信取决于注意力掩码。下表按查询分支列出可访问的特征，论文架构图及完整矩阵见[第 2.1.3 节](#视频与动作联合训练的跨设备通信)。

| 查询位置 | [Fast-WAM 首帧模式](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/src/fastwam/models/wan22/fastwam.py#L405-L418) | [OpenWAM Mutual 模式](https://github.com/OpenWAM-Official/OpenWAM/blob/74457862cd39f4f0147e99eced627931a5617ed1/configs/model/dual_system.yaml#L27-L31) |
| --- | --- | --- |
| 当前观测 | 当前观测 | 当前观测 |
| 未来视频 | 当前观测、未来视频 | 当前观测、未来视频、动作 |
| 动作 | 当前观测、动作 | 当前观测、未来视频、动作 |

两种配置的输入长度相同时，Mutual 模式增加了未来视频与动作之间的双向注意力。若按分支分卡，新增依赖将同时影响前向特征传输和反向梯度通信。

#### 1.4.2 公开实践：注意力掩码与合批计算

[Praxis-1 表 11](https://arxiv.org/html/2612.04352v1#S10.T11)在 64 张 H100 上分别测试了两项优化。两项数据衡量各自训练阶段的吞吐变化，不能直接相乘。

| 训练阶段 | 优化方式 | 训练吞吐相对各自基线 |
| --- | --- | ---: |
| 视频训练 | 需要计算的注意力块中约 90% 完全可见，直接跳过块内逐项掩码判断 | **1.57 倍** |
| 视频与动作联合训练 | 将多组动作的注意力计算合并到一次 FlexAttention 调用，动作专家单次耗时从约 480 ms 降至 72 ms | **1.48 倍** |

**结论：混合注意力并行需要在保持原有掩码语义的前提下，按有效计算量均衡负载，按跨分支可见范围传输特征。**

<a name="自动优化与自进化"></a>

### 1.5 AI Infra 自动优化与自进化

#### 1.5.1 训练程序的优化范围

具身训练的优化范围由数据时序、分支依赖和损失定义共同限定。数据侧可合并重复解码请求，但须保持各相机的源帧、动作区间和补齐标记一致。模型侧可调整分片方式和通信顺序，但须保持注意力可见范围、梯度路径及损失归约方式一致。

#### 1.5.2 AI Infra 自动优化实践

| 公开项目 | 发布团队 | 公开内容与验证方法 | 对具身训练的启发 |
| --- | --- | --- | --- |
| [AutoResearch](https://github.com/karpathy/autoresearch) | Andrej Karpathy（个人项目） | 公开训练脚本与智能体实验规则。每次训练 5 分钟，按验证集每字节比特数筛选改动 | 复用实验记录与回滚流程。评测系统加速时固定训练目标和工作量 |
| [ForgeTrain](https://github.com/OpenBMB/ForgeTrain) | [面壁智能](https://openbmb.cn/newsroom/forgetrain-ai-written-training-framework)（OpenBMB 社区发布） | 已开源智能体生成的预训练框架，生成框架所用的工具链仍列为待发布 | 对生成的模型专用实现先逐层核对数值，再验证完整参数更新 |
| [ResearchBoost-Agent · RSI-Infra Bench](https://github.com/DAGroup-PKU/ResearchBoost-Agent/tree/bench) | [北京大学 DAGroup](https://github.com/DAGroup-PKU) · ResearchBoost-Agent 团队 | 公开 8 道训练加速题，由固定判题器检查正确性并计时。MiniMax M4 是参评模型之一 | 逐项核验相机覆盖范围、分支执行记录与训练工作量 |
| [RedRSI-Serve](https://github.com/redai-studio/RedRSI-Serve) | 小红书 [RAI Studio · RedRSI 团队](https://arxiv.org/pdf/2612.18163) | 公开推理服务优化系统，通过热更新缩短候选验证周期 | 复用训练环境，正式复测前重置权重、优化器和随机状态 |
| [Recurva](https://github.com/LARK-AI-Lab/Recurva) | [香港科技大学（广州）LARK 实验室](https://github.com/LARK-AI-Lab)等 | 公开嵌套优化框架。外层提出新的优化方法，运行内层实验评估该方法的收益 | 分别管理训练代码与优化流程的版本，在留出任务上检验改进 |
| [MiniMax M2.7 自改进实践](https://www.minimax.io/blog/minimax-m27) | MiniMax | [模型仓库](https://github.com/MiniMax-AI/MiniMax-M2.7)与技术文章公开了实验方法。内部系统收集反馈、构建评测集并更新技能与记忆，未见完整实验工具链源码 | 将取数诊断、通信分析等经验写成可复测的技能，独立验证技能更新能否减少后续实验成本 |

<a name="自动调优与自进化的技术路线"></a>

#### 1.5.3 自动优化与递归自改进的评价方法

训练程序优化以端到端吞吐为评价指标。递归自改进（RSI）的评价对象是系统根据试验结果修订的优化方法，包括瓶颈诊断顺序、候选方案筛选规则和停止条件。

以视频预取为例，调整预取深度属于训练程序优化。若多次试验表明，取数与计算充分重叠时增加预取深度无法缩短步时，系统可据此修订搜索规则，仅在设备等待数据时开展预取调优。

验证该规则时，新旧流程使用相同的历史记录和算力预算，在未参与规则制定的任务上独立运行。比较两组达到同一吞吐目标的比例及所需卡时，并计入规则生成与验证成本。具体对照实验见[第 4.6 节](#训练校验与自动优化对照实验)。

<a name="具身模型与并行依赖"></a>

## 2 具身模型、数据与训练生态

<a name="三类具身模型的训练目标"></a>

### 2.1 典型具身模型架构

本节按训练目标区分三类任务。视觉语言动作模型（VLA）根据观测和指令预测动作。动作条件世界模型（WM）根据已知动作预测环境变化。世界动作模型（WAM）同时学习未来视频和动作。分类依据是具体训练配置，同一模型可支持多种任务。

<a name="冻结主干网络下的动作头训练与调度"></a>

#### 2.1.1 视觉语言动作模型（VLA）

![GR00T N1.7 的视觉语言主干、机器人状态编码与动作去噪网络](https://raw.githubusercontent.com/NVIDIA/Isaac-GR00T/main/media/model-architecture.png)

*图 6　[GR00T N1.7 官方架构图](https://github.com/NVIDIA/Isaac-GR00T#readme)*

**GR00T N1.7** 的视觉语言主干（System 2）编码图像和指令。机器人状态经独立编码后，与加噪动作序列一同输入扩散 Transformer（System 1）。动作头通过交叉注意力读取主干特征，逐步生成连续动作。主干冻结时，动作头训练仍依赖主干的前向输出。

![π0.5 预训练阶段的离散动作表示与后训练阶段的连续动作专家](https://arxiv.org/html/2504.16054v1/Figure_3.png)

*图 7　[π0.5，论文图 3](https://arxiv.org/html/2504.16054v1)　预训练与后训练阶段的动作表示*

**π0.5** 在预训练阶段通过 FAST 将连续动作编码为离散 token，与文本等数据共同训练。后训练阶段引入动作专家，通过流匹配学习连续动作块。两个阶段采用不同的动作表示与损失函数，训练吞吐需分阶段统计。

#### 2.1.2 动作条件世界模型（WM）

**Cosmos-Predict2.5** 的 [Bridge 训练任务](https://github.com/nvidia-cosmos/cosmos-predict2.5/blob/main/docs/post-training_video2world_action.md)以首帧和已知动作序列为条件，对加噪的未来视频特征进行去噪。每个样本包含 13 帧画面和 12 步动作，每步动作对应相邻两帧之间的状态变化。损失仅针对视频预测计算。

**Cosmos 3** 在同一网络中通过改变已知条件和预测目标支持多种任务。[论文图 4](https://arxiv.org/html/2606.02800v4#S2.SS2)给出了三种配置。前向动力学模式以动作为条件预测视频，逆动力学模式根据视频推断动作，策略模式联合生成视频与动作。本节讨论前向动力学模式。

[论文图 5](https://arxiv.org/html/2606.02800v4#S2.SS3)展示了 Cosmos 3 的 Mixture-of-Transformers 结构。自回归序列和扩散序列分别经过独立的归一化层与前馈网络，通过共享自注意力交换信息。

<a name="视频与动作联合训练的跨设备通信"></a>

#### 2.1.3 世界动作模型（WAM）

**Fast-WAM** 采用视频与动作双分支结构。视频编码器将当前观测和未来帧映射为潜变量，动作编码器将连续动作映射为动作特征。训练时，当前观测保持无噪声，未来视频与动作分别加噪，由 Video DiT 和 Action DiT 分别预测。

![Fast-WAM 的视频与动作编码器、双 DiT 及训练注意力掩码](figures/fastwam-fig2.png)

*图 8　[Fast-WAM，论文图 2，训练部分](https://arxiv.org/pdf/2603.16666v1#page=5)　蓝色表示视频特征，黄色表示动作特征。*

图中右侧矩阵的动作行仅允许访问当前观测 `f₀` 和动作序列。未来视频提供训练监督，但动作预测不依赖未来帧的去噪结果。

**OpenWAM** 支持单系统、双系统与三系统结构。下图下半部分展示了视频与动作共享网络、分别建模以及引入视觉语言分支的不同组合。模型的分支组成与分支间的注意力可见范围可以分别配置。

![OpenWAM 视觉编码器、主干网络组合和四种注意力可见模式](figures/openwam-fig2.png)

*图 9　[OpenWAM，论文图 2](https://arxiv.org/pdf/2609.07398v1#page=5)　下方为网络结构，右上方为四种注意力掩码。*

以双系统联合自注意力为例，视频和动作各自保留独立的处理分支。采用 Mutual 掩码时，两类预测特征可以双向交互。采用 Isolated 掩码时，两类分支仍可读取当前观测，但未来视频和动作之间没有直接注意力连接。

<a name="数据与模型并行优化方向"></a>

### 2.2 轨迹数据与训练样本

![三类训练任务的输入与监督目标对照](figures/tasks.svg)

*图 10　同一轨迹在三类训练任务中的输入与监督目标*

机器人轨迹按时间记录多路图像、机器人状态与控制动作。训练样本以轨迹内的同一时刻为起点，按模型配置选取观测帧和动作区间。

| 训练配置 | 观测与动作窗口 | 监督范围 |
| --- | --- | --- |
| [GR00T N1.7](../../../hyper_parallel/models/groot_n17/recipes/libero_spatial.yaml) | 根据策略配置确定观测与动作偏移 | 由 `action_mask` 标识有效动作元素 |
| [π0.5](../../../hyper_parallel/models/pi05/recipes/libero_spatial.yaml) | 将连续动作组织为固定长度的动作块 | 按批量与动作步数统计监督单位 |
| [OpenWAM-α](../../../hyper_parallel/models/openwam_alpha/recipes/libero.yaml) | 每路相机取 9 帧，帧间隔为 4 个动作步 | 视频与动作分别计算损失 |
| [FastWAM](../../../hyper_parallel/models/fastwam/recipes/libero_spatial.yaml) | 将首帧、未来视频和动作组织为联合训练样本 | 分别核对动作分支的可见范围与视频监督范围 |
| Cosmos Bridge | 13 帧视频对应 12 步动作 | 首帧提供条件，后续视频特征参与监督 |

[监督计数实现](../../../hyper_parallel/components/losses/model_output.py#L100-L125)中，GR00T 统计掩码非零元素，π0.5 取动作张量前两维之积。跨卡归约需核对各微批的有效监督数量。例如两个微批的有效元素数分别为 2 和 6，平均损失分别为 1 和 3，按元素加权的全局均值为 2.5，直接平均则为 2。

<a name="行业方案对照"></a>

<a name="通用训练框架与模型专用实现"></a>

### 2.3 开源训练框架与模型套件

| 团队与项目 | 公开实现与定位 | 对具身训练框架的启示 |
| --- | --- | --- |
| 百度百舸 · LoongForge-Embodied | 在统一的 PyTorch 训练后端支持多种 VLA、WAM，按模型选择分片策略及冻结特征缓存 | 统一分布式接口，允许各模型声明哪些特征可复用 |
| Hugging Face · LeRobot | 机器人学习工具库，按轨迹和字段组织视频、状态与动作 | 共用数据接口，保留各模态独立的采样窗口 |
| 逐际动力 · FluxVLA | 通过统一配置和模块接口衔接数据、训练与部署 | 将模型适配与训练流程分离，便于替换单个组件 |
| NVIDIA · Cosmos、Isaac-GR00T | 分别提供动作条件视频后训练与动作模型训练实现 | 以各自官方实现校验输入、损失与参数更新 |
| 阿里通义 · Qwen-Robot Suite | 模型套件，公开资料介绍跨机器人操作数据对齐与世界建模 | 参考多机器人数据表示，未核实完整开源训练框架 |

<a name="数据处理与一致性检查"></a>

## 3 具身训练框架总体设计

![具身训练框架总体架构，覆盖模型任务、模型适配、四类并行策略、HyperParallel 通用能力与 RSI 自动优化](figures/embodied-training-architecture.svg)

*图 11　具身训练框架总体架构（设计方案） · [查看原图](figures/embodied-training-architecture.svg)*

### 3.1 四套具身配方的并行现状

本分支的[四套 LIBERO 配方](STATUS.md)默认单卡运行，多卡路径采用**全分片数据并行（FSDP2）**。各卡处理不同样本，分片存储模型参数、梯度和优化器状态。四套配方都在根模块统一收集参与分片的参数，差别在于哪些模块参与训练、哪些参数保留副本。

| 模型 | 多卡时的分片范围 | 同一卡上完成的计算 |
| --- | --- | --- |
| [GR00T N1.7](../../../hyper_parallel/models/groot_n17/recipes/libero_spatial.yaml#L1-L26) | 视觉语言主干和动作头共用根模块分片边界 | 动作头读取本卡主干输出并预测动作 |
| [π0.5](../../../hyper_parallel/models/pi05/recipes/libero_spatial.yaml#L1-L20) | 动作专家及相关投影参与分片，冻结的主干在各卡保留副本 | 主干与动作专家执行联合注意力 |
| [Fast-WAM](../../../hyper_parallel/models/fastwam/recipes/libero_spatial.yaml#L1-L36) | 视频专家、动作专家及本体状态投影参与分片，冻结的 VAE 保留副本 | 视频与动作分支联合去噪 |
| [OpenWAM-α](../../../hyper_parallel/models/openwam_alpha/recipes/libero.yaml#L1-L39) | 按上游配置排除冻结参数，其余参数统一分片 | 视频与动作分支联合前向，分别计算损失 |

[通用 HyperAutoModel](../../../hyper_parallel/models/_transformers/model_builder.py#L252-L295) 可规划张量并行（TP）、上下文并行（CP）和专家并行（EP）布局，再按配置[应用 FSDP2](../../../hyper_parallel/models/_transformers/model_builder.py#L727-L747)。上述配方使用的[具身构建函数](../../../hyper_parallel/models/embodied.py#L295-L331)要求数据并行度和分片度都等于进程总数。**增加卡数可以分摊模型状态，但每张卡仍要处理完整的本地视频窗口，并执行该样本的各个分支。** 

<a name="视频帧与动作序列的时序校验"></a>
<a name="重叠窗口的数据复用"></a>
<a name="轨迹窗口负载均衡"></a>

### 3.2 从长序列负载均衡到具身轨迹调度

**同样多的 token，计算量可能不同。** 一张卡处理一条 8,192 token 的序列，另一张卡处理两条独立的 4,096 token 序列。两卡 token 总数相同，前者的因果注意力计算量约为后者的两倍。HyperParallel 已能根据样本元数据估算计算成本，在数据并行组内重新分配样本。

**同样多的视频帧，读取成本也可能不同。** [OpenWAM-α 的 LIBERO 配方](../../../hyper_parallel/models/openwam_alpha/recipes/libero.yaml#L66-L97)在 32 个动作步内，每路相机按 4 步间隔取 9 帧。若同一轨迹的两个完整窗口起点相差 4 步，每路相机就有 8 帧重叠。将两个窗口分给不同进程，可能重复解码这些帧。[现有配方](OPENWAM_CASE.md)使用固定组批，尚未接入上述成本调度。

| 环节 | HyperParallel 已有能力 | 具身训练的能力缺口 |
| --- | --- | --- |
| 成本估计 | [默认模型](../../../hyper_parallel/distributed_data/cost_model.py#L249-L275)估算主干线性层和注意力计算量，不计视频解码、ViT 和 VAE 开销。 | 结合视角数、帧数、分辨率和动作长度，估算各分支计算量及无法被训练覆盖的取数时间。 |
| 跨卡组批 | [贪心分配](../../../hyper_parallel/distributed_data/balancing_algorithm.py#L221-L292)优先安排高成本样本，满足容量条件时再对[两个 Pack 重新分配](../../../hyper_parallel/distributed_data/balancing_algorithm.py#L434-L480)。 | 保持相机、状态与动作的时间对应关系，以完整窗口为分配单位。混合分辨率和帧数时，需先按可合批的形状分桶。 |
| 数据读取 | 可索引数据集提供离线元数据后，[目标卡按计划直接读取](../../../hyper_parallel/distributed_data/native_source.py#L344-L365)，省去为均衡而跨卡搬运样本的开销。 | 根据轨迹、相机和源帧索引识别重叠窗口，在同一读取进程复用解码帧，同时保留各窗口独立的随机增强。 |
| 异步预取 | [独立数据进程](../../../hyper_parallel/distributed_data/process_data.py#L182-L242)通过双缓冲准备下一批数据，[独立复制流](../../../hyper_parallel/distributed_data/device_prefetch.py#L178-L218)负责从主机异步传输到设备。 | 视频解码耗时和缓存占用随窗口变化，固定预取深度难以同时避免设备等待和内存峰值过高。 |

<a name="子模型分片与调度"></a>

### 3.3 从模型参数分片到异构子模型协同

**参数量与执行时间并不成比例。** [第 1.2 节](#异构子模型的分片与设备分配)的 Praxis-1 案例中，动作专家仅占两分支总参数量的 1.15%，却占单步训练时间的约 13%，还要读取视频主干 8 层的特征。按参数量分卡会低估动作分支的计算需求，跨卡传输又可能让动作分支等待主干。

| 环节 | HyperParallel 已有能力 | 具身训练的能力缺口 |
| --- | --- | --- |
| 参数收集 | [FSDP2Manager](../../../hyper_parallel/distributed/_builder/fsdp_adapter.py#L801-L845)支持按根模块或选定子模块分片。GR00T 直接调用内部模型的 `forward`，当前在外层统一收集参数。 | 为主干和动作头分别确定能触发参数收集、释放的调用边界，缩短两侧完整参数同时驻留的时间。 |
| 设备分配 | [具身构建入口](../../../hyper_parallel/models/embodied.py#L295-L331)让主干和动作分支共用同一组设备。 | 按各分支的计算耗时、峰值显存和特征传输量决定是否分组、各用多少卡。 |
| 跨层依赖 | [策略封装](../../../hyper_parallel/components/modules/policy.py#L100-L124)保留原生前向，动作头可直接读取本卡主干特征。 | 分组后需按动作分支的使用顺序传输各层特征。动作损失参与主干更新时，还要将多条路径的梯度汇总回对应层。 |

<a name="视频序列并行"></a>

### 3.4 从通用上下文并行到视频时空切分

**模型参数能放进显存，单条视频的激活仍可能放不下。** 按第 4.3 节的分块假设，Cosmos Bridge 的 13 帧短窗口对应 1,280 个视频位置。扩展到 81 帧、720 × 1,280 分辨率后，单路视频就有 75,600 个位置。FSDP2 分摊模型状态，单个窗口的激活占用仍随序列增长。

| 环节 | HyperParallel 已有能力 | 具身训练的能力缺口 |
| --- | --- | --- |
| 样本分配 | [具身配方](../../../hyper_parallel/models/embodied.py#L269-L330)按数据并行方式向各卡分发不同样本。 | 同一 CP 组内各卡需处理同一轨迹窗口的不同部分，组间才分配不同样本。 |
| 位置切分 | [ContextParallel](../../../hyper_parallel/core/context_parallel/context_parallel.py#L425-L455)支持按序列维切分注意力输入，在序列维和注意力头维之间[转换布局](../../../hyper_parallel/core/context_parallel/context_parallel.py#L385-L423)。 | 切分后保留每个位置的视角、时间和空间坐标，让视频块、位置编码、噪声与对应动作区间始终对齐。 |
| 监督归约 | [监督计数接口](../../../hyper_parallel/components/losses/model_output.py#L100-L125)可按掩码统计有效元素。 | 各卡持有的有效预测位置数可能不同。首帧条件和补齐位需排除，视频与动作损失分别按全局有效监督数归约。 |

<a name="混合注意力调度"></a>

### 3.5 从序列均分到混合注意力负载均衡

**分到相同数量的查询位置，各卡需要访问的特征仍可能不同。** [第 1.4 节](#混合注意力并行)中，Fast-WAM 首帧模式的动作查询只读取当前观测与动作，OpenWAM Mutual 模式还允许动作与未来视频相互访问。视频和动作分卡后，后一种模式需要额外的双向通信。

| 环节 | HyperParallel 已有能力 | 具身训练的能力缺口 |
| --- | --- | --- |
| 识别分支 | [ContextParallel.apply](../../../hyper_parallel/core/context_parallel/context_parallel.py#L473-L526)通过模块钩子识别查询、键和值（Q、K、V）。 | [OpenWAM](../../../hyper_parallel/models/openwam_alpha/recipes/libero.yaml#L1-L8)在联合前向中调用各分支投影。并行接口还需获知拼接后的分支边界、全局位置和可见范围。 |
| 计算均衡 | [首尾查询交换](../../../hyper_parallel/core/context_parallel/context_parallel.py#L455-L471)可调整查询分布，适用于 `ulysses_degree=1` 的路径。 | 视频与动作的可见范围由掩码决定。需区分完全可见、部分可见和完全屏蔽的块，按有效计算量分配查询块。 |
| 特征通信 | [完整 K/V 收集](../../../hyper_parallel/core/context_parallel/context_parallel.py#L580-L612)让每张卡都能访问全序列的键和值。 | 根据本卡查询实际可见的范围传输 K/V。若一个查询访问多卡特征，仍需在全部可见位置上统一归一化，并将梯度累加回源分片。 |

<a name="任务配置与调优流程"></a>

## 4 具身训练 RSI 与 Benchmark 设计

<a name="41-业内研究智能体的架构与演进"></a>

### 4.1 从程序搜索到研究智能体的递归自改进

<a name="autoresearch-单智能体实验闭环"></a>

**Andrej Karpathy · AutoResearch 的单智能体实验流程**

![AutoResearch 单智能体修改训练代码、评测、记录和回滚的流程](figures/autoresearch-loop.svg)

*图 12　AutoResearch 单智能体实验流程。根据官方仓库 [program.md](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/program.md#L92-L110)、[train.py](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/train.py#L603-L622) 和 [prepare.py](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/prepare.py#L31) 绘制，版本 228791f。[查看大图](figures/autoresearch-loop.svg)*

[AutoResearch](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/README.md#L7-L17) 将实验规则与训练代码分开。研究者在 `program.md` 中规定目标和允许修改的范围，智能体先运行原始配置建立基线，随后只修改 `train.py`。每轮训练结束后，`prepare.py` 中的评测函数计算验证集每字节比特数（`val_bpb`），供智能体比较本轮与已保留的版本。

[仓库的示例记录](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/program.md#L83-L104)展示了连续两次修改。智能体将学习率提高到 0.04 后，`val_bpb` 从 0.9979 降至 0.9932，保留该提交。随后改用 GeLU 激活函数，指标升至 1.0050，智能体撤销这次修改，保留上轮的学习率设置。两次结果都写入 `results.tsv`，供后续选取实验方向。

AutoResearch 由智能体逐轮改进训练程序，研究者维护实验规则。本文的具身训练 Benchmark 复用这套记录和回滚机制，固定训练工作量与质量门槛，比较完成相同参数更新所需的时间。

**Google DeepMind · AlphaEvolve 的程序搜索架构**

![AlphaEvolve 从程序库抽样，由模型生成修改，评估后写回程序库](figures/alphaevolve-fig2.png)

*图 13　[Google DeepMind，AlphaEvolve，图 2（v1，第 4 页）](https://arxiv.org/pdf/2506.13131v1#page=4) · 保留完整架构图，裁去页眉和原图注。*

AutoResearch 从最近保留的提交继续修改。AlphaEvolve 则从程序库中选取已有实现，由语言模型生成代码修改，评估器执行修改后的程序并打分。控制器将新程序和分数写回程序库，供下一轮搜索使用。图 13 右侧输出的是得分最高的程序。

**Weco AI · AIDE² 的双层搜索架构**

![AIDE² 左侧为研究智能体版本树，中间为多任务优化，右侧为具体任务代码](figures/aide2-fig1.png)

*图 14　[Weco AI，AIDE²，图 1（v1，第 2 页）](https://arxiv.org/pdf/2609.26457v1#page=2) · 保留完整架构图，裁去页眉和原图注。*

AIDE² 将研究智能体自身的代码也纳入搜索。图 14 左侧的外循环生成新版智能体，中间的内循环让它在多项研发任务上修改右侧的任务代码。每道题的公开分数用于筛选程序，留出任务的独立评分用于筛选智能体。入选的智能体继续改写自身代码，形成递归自改进（RSI）。

**策略、技能与自我修改机制的对比**

| 代表系统 | 更新机制 | 更新对象 |
| --- | --- | --- |
| 策略学习 · [阿里通义 · AgentEvolver，图 2](https://arxiv.org/html/2511.10395v1) | 智能体生成任务，用历史经验引导探索，将结果归因到具体决策并训练策略。 | 智能体在新任务上采用更新后的决策策略。 |
| 技能更新 · [Microsoft Research · SkillOpt，图 1、2](https://www.microsoft.com/en-us/research/blog/skillopt-agent-skills-as-trainable-parameters/) | 执行模型保持冻结，优化模型依据运行记录小幅修改技能文本，验证得分提高后才采纳。 | 后续任务调用通过验证的技能版本。 |
| 递归修改 · [Meta FAIR 等 · DGM-Hyperagents，图 1](https://arxiv.org/html/2603.19461v1) | 任务智能体负责解题，元智能体可以修改任务智能体，也可以修改自身的改进程序。 | 后代既能改变解题方法，也能改变生成下一代的方法。 |

### 4.2 HyperInfraRSI 的现有能力与具身训练缺口

![HyperInfraRSI 上层依次进行性能分析、规划、试验与验收，下层审查并复用试验记录](figures/hyperinfrarsi-fig1.png)

*图 15　[HyperInfraRSI，图 1（v1，第 2 页）](https://arxiv.org/pdf/2612.05885v1#page=2) · 保留完整架构图，裁去页眉和原图注。*

**上层优化当前训练任务。** 图中以显式因果掩码为例。性能分析发现构造掩码的开销，规划智能体提出改用隐式因果注意力。组件控制器检查输出和梯度，训练控制器确认新路径实际执行，并在关闭性能采集后测量完整步时。只有数值正确且收益超过噪声的改动，才成为下一轮参考实现。

**跨任务经验复用。** 图 15 下方的试验台账记录每次改动及验收结果。经审查和去重后，可复用的操作步骤、检查规则与测试进入版本库，供规划智能体在后续任务中调用。第 4.6 节分别评估复用已有经验和改写规划方法带来的收益。

[论文表 1 的多模态案例](https://arxiv.org/html/2612.05885v1)中，Qwen2.5-VL-3B 已配置后台预取，实际训练入口却绕过了预取器。接通后，诊断运行的取数等待中位数从 313 毫秒降至不足 1 毫秒，关闭性能采集后的监督 token 吞吐提高 8.04%。

[独立仓库的调优流程](https://github.com/mindspore-ai/hyper-infrarsi/blob/057828e2e5abec6e42b70ea00c04fbdf964933f6/docs/tutorials/workflow.md#L11-L28)由智能体会话选择实验、管理作业和提名候选，任务方保管基线并独立验收。下表依据仓库版本 [057828e2](https://github.com/mindspore-ai/hyper-infrarsi/tree/057828e2e5abec6e42b70ea00c04fbdf964933f6) 列出具身训练可复用的能力与待补齐的接口。

| 环节 | HyperInfraRSI 已有实现 | 具身训练还需补齐 |
| --- | --- | --- |
| 定义任务 | [Task](https://github.com/mindspore-ai/hyper-infrarsi/blob/057828e2e5abec6e42b70ea00c04fbdf964933f6/infrarsi/harness/baseline.py#L47-L66) 固定原程序、设备、全局批量、每步 token 数、计时窗口和容差。 | 给每个轨迹窗口绑定相机、源帧、动作区间、掩码和噪声。区分样本数、有效动作元素和视频预测位置，避免副本重复计数。 |
| 定位瓶颈 | [性能分析工具](https://github.com/mindspore-ai/hyper-infrarsi/blob/057828e2e5abec6e42b70ea00c04fbdf964933f6/profiler/profile_tool.py)可分析主机线程、设备空闲、算子耗时与通信重叠。 | 将取数、解码、视频编码、动作分支和跨层传输关联到同一训练步，找出最慢卡等待哪条依赖。 |
| 构造候选 | [compile_pipeline](https://github.com/mindspore-ai/hyper-infrarsi/blob/057828e2e5abec6e42b70ea00c04fbdf964933f6/infrarsi/compiler/api.py#L387-L405) 将训练计算图变换为可执行程序，支持[并行布局、激活管理与通信调度](https://github.com/mindspore-ai/hyper-infrarsi/blob/057828e2e5abec6e42b70ea00c04fbdf964933f6/ARCHITECTURE.md#L34-L56)。 | 对接四套具身配方的联合前向、冻结模块和损失归约。显式描述时空位置、分支依赖与混合注意力掩码。 |
| 缩短试验周期 | [离线仿真](https://github.com/mindspore-ai/hyper-infrarsi/blob/057828e2e5abec6e42b70ea00c04fbdf964933f6/ARCHITECTURE.md#L58-L69)筛选布局，固定布局下可用 [Trials.trial](https://github.com/mindspore-ai/hyper-infrarsi/blob/057828e2e5abec6e42b70ea00c04fbdf964933f6/preflight/hot_reload/managed.py#L468-L473) 在常驻作业中试跑兼容候选。 | 视频随机读取和缓存命中会改变等待时间。需保留真实数据通路，区分冷、热缓存，避免候选继承上轮已解码数据。 |
| 独立验收 | [evaluate](https://github.com/mindspore-ai/hyper-infrarsi/blob/057828e2e5abec6e42b70ea00c04fbdf964933f6/infrarsi/harness/acceptance.py#L126-L190) 先重复运行基线，再比较候选的损失与梯度范数并配对计时。[数值对照工具](https://github.com/mindspore-ai/hyper-infrarsi/blob/057828e2e5abec6e42b70ea00c04fbdf964933f6/infrarsi/trainer/parity.py#L437-L459)还可检查梯度、权重与优化器状态。 | 增加时序、监督覆盖、长程收敛和任务效果检查。视频预测需检验动作条件是否生效，策略训练需检验闭环成功率。 |
| 经验与规则更新 | [历史记录](https://github.com/mindspore-ai/hyper-infrarsi/blob/057828e2e5abec6e42b70ea00c04fbdf964933f6/docs/tutorials/workflow.md#L26-L32)可供复盘。HyperParallel 的[历史控制器快照](https://github.com/mindspore-ai/hyper-parallel/tree/654449c7e/.agent/skills/mfu-riser)另有试验归档和经验记录。 | 将经验、修改规则和规则生成程序分别版本化，保留父版本、失败反例和成本。尚未在本分支建立跨任务递归评测。 |

具身训练的独立验收还需核对每路相机的源帧、各分支的执行记录和有效监督数量。遗漏一个视角或跳过视频损失都可能缩短步时，仅凭耗时、总损失和梯度范数难以识别这类错误。

<a name="具身评测题"></a>

### 4.3 具身训练 Benchmark 的任务设计

[首轮评测](rsi-tasks/README.md)以 [GR00T 首题](rsi-tasks/GR00T-DRAFT.md)为起点。每道题给出一份可以复跑的训练程序，固定硬件、初始状态、训练工作量和质量要求，允许智能体修改数据读取、等价算子、并行布局与通信调度。**题目按训练目标划分，同一道题允许多种优化方法。** 下表为设计草案，尚未形成正式成绩。

| 任务与用途 | 对应第三章的优化问题 | 判题器需要识别的错误 |
| --- | --- | --- |
| E02 · 判题器回归，不计分 | 对正确重放和单一故障版本执行同一套检查 | 动作错一帧、掩码错误、归约分母错误、跳过参数更新 |
| GR00T N1.7 · 首道策略训练题 | 多视角读取与预取、主干和动作头分片 | 少读相机、改变可训练参数、遗漏有效动作监督 |
| OpenWAM-α · 视频与动作联合训练 | 重叠帧复用、双分支调度和混合注意力 | 窗口跨越轨迹边界、缺失视频损失、改变跨分支可见范围 |
| Cosmos Bridge · 动作条件视频预测扩展题 | 视频时空切分、重计算与通信重叠 | 降低分辨率、减少预测帧、忽略动作条件 |
| Fast-WAM 与 π0.5 · 两道独立留出题 | 冻结工作流后，分别考察联合注意力优化与冻结主干下的经验迁移 | Fast-WAM 检查未来帧泄漏，π0.5 检查动作计数与随机过程 |

**首题示例 · GR00T N1.7**　在指定昇腾环境和 LIBERO Spatial 数据上，缩短完成固定次数监督微调更新的总时间。首版固定样本交付顺序，允许内部重排读取后还原。相机、分辨率、动作长度、可训练参数、精度、优化器和全局有效批量保持一致。开放跨卡样本重分配时另立题目版本，防止改变批次组成后沿用原分数。

<a name="动作条件视频预测"></a>
<a name="视频序列长度的计算口径"></a>

**扩展题示例 · Cosmos Bridge**　[Bridge 示例](https://github.com/nvidia-cosmos/cosmos-predict2.5/blob/main/docs/post-training_video2world_action.md)使用 13 帧、256 × 320 的视频窗口，配对 12 步七维动作。固定首帧、动作区间和噪声后，比较同一预测目标下的训练耗时。

![视频帧、动作和噪声构成一次训练更新](figures/video-step.svg)

*图 16　动作条件视频预测的训练过程示意*

按首帧保留、时间压缩 4 倍、空间压缩 8 倍、空间分块 2 × 2 估算，13 帧对应 4 × 16 × 20 = **1,280** 个视频位置。若扩展到 81 帧、720 × 1,280，则为 21 × 45 × 80 = **75,600**。三路独立编码后拼接才会达到 226,800。两种分辨率应分别建题，以实际分块张量核定长度。

<a name="多智能体优化与独立评测"></a>

### 4.4 从候选搜索到独立验收

![任务定义、智能体、集群和独立评测](figures/system.svg)

*图 17　拟议的具身调优流程。单智能体和多智能体共用评测端。*

**开发阶段**　智能体在公开样本上定位瓶颈、修改程序并记录结果。以 OpenWAM-α 为例，相邻窗口复用源帧后，如果解码量下降而最慢卡步时不变，应检查解码是否已被计算覆盖。只有开发集诊断、改动与结果进入经验库。

**提名阶段**　预算到期或达到停止条件时，智能体提交一个候选的代码、配置、依赖、启动命令与完整试验记录。开发阶段可以从当前最优版本继续修改，最终加速比始终相对冻结基线计算。

**验收阶段**　任务方从同一初始状态重新启动训练，使用独立保管的样本、计时器和判题器。隐藏样本与逐例结果不回流到搜索过程。输入或更新语义改变的候选直接淘汰，证据不足时按预先约定补测。

<a name="独立复测与对照实验"></a>

<a name="评测条件与质量门槛"></a>

### 4.5 单题评分与质量门槛

GR00T 以官方实现 B0 确定动作语义，以独立 LeRobot 训练 B1 验证学习效果，再将通过对齐的 Hyper 实现冻结为 B2。[现有冒烟脚本](../../../scripts/smoke_groot_n17.py)与 Hyper 共用部分构建逻辑，[配方](../../../hyper_parallel/models/groot_n17/recipes/libero_spatial.yaml)仅设置一次更新且关闭存档。首步重放可定位差异，完整训练、保存恢复和闭环评测仍需补齐。

![只读评测环境、候选验收和独立复测](figures/grading.svg)

*图 18　候选通过质量检查后，在独立环境中复测性能*

按[验收协议](ACCEPTANCE.md)，GR00T 依次检查输入与监督、单步梯度和参数更新、多步训练与断点恢复、收敛曲线、LIBERO 闭环表现。相同任务与初始状态下，策略成功率须达到预先登记的最低水平，相对 B2 的下降也须在允许范围内。视频题另查留出预测误差及打乱动作后的敏感性。若参考模型本身对动作不敏感，该项暂不能判定。

**质量通过后，只按端到端吞吐加速比计分。** 预热后关闭诊断探针，计时包含真实取数、全部累积微步、反向传播、同步和参数更新，取最慢卡耗时。固定全局有效样本数，重复分片只计一次。启动和缓存构建成本单列，不允许把正常预处理移出计时窗口。

| 计时口径 | 执行顺序与统计方式 |
| --- | --- |
| [HyperInfraRSI 上游实现](https://github.com/mindspore-ai/hyper-infrarsi/blob/057828e2e5abec6e42b70ea00c04fbdf964933f6/infrarsi/harness/measurement.py#L114-L125) | 交替执行基线与候选、候选与基线，至少三对。对耗时比取几何平均，按增益的 95% 置信区间下界判断是否超过预设门槛。 |
| [具身项目评分草案](ACCEPTANCE.md) | 独立进程依次运行 B2 前测、候选 A、B2 后测。每组用两次基线耗时的均值除以候选耗时，跨组报告中位数与各组结果。基线漂移超限的组无效。 |

例如两次 B2 耗时为 119 秒和 121 秒，候选耗时为 100 秒，按具身草案该组加速比为 **1.20 倍**。这是计算示例。接入上游评测器时需单独实现具身计时与汇总规则，不能直接采用上游增益字段。

<a name="训练校验与自动优化对照实验"></a>

### 4.6 研究效率与递归自改进评测

单题加速比衡量交付程序。比较研究智能体时，固定每题目标加速比、初始代码、设备、工具和总预算，记录达到目标所需的成本。按下表逐项改变一个因素，区分不同来源的收益。

| 评测维度 | 对照设计 | 判断依据 |
| --- | --- | --- |
| 智能体分工 | 无跨任务历史，比较单智能体和固定分工的多智能体，另列人工参照。 | 同预算下的达标率与达标卡时，单列人工和模型调用成本。 |
| 跨任务经验迁移 | 固定流程，对比无历史、直接复用和按瓶颈筛选。后两组使用同一经验库。 | 先改变缓存条件，再分别考察留出的 Fast-WAM 和 π0.5。缓存条件变化只能说明同一模型内的适用性。 |
| 单次工作流改进 | 根据开发题修改诊断顺序或候选选择规则，冻结新旧版本，在相同历史和未见负载上配对运行。 | 比较达标率和成本，计入生成与筛选新规则的开销。 |
| 多代递归改进 | 对照组始终使用初始修改程序。实验组允许入选版本继续修改下一代的生成与筛选方法。两组使用相同累计预算。 | 保存各代父版本与变更记录。在未参与版本选择的最终题集上比较多代结果，区分一次改进和持续收益。 |

**达标率 = 预算内通过质量门槛且达到目标的运行次数 ÷ 全部预定运行次数。** 超时、失败和未达标运行均计入分母。并行作业按各自卡数乘耗时后求和，失败试验也计入总卡时。单列达标运行的用时分布与未达标次数。已用于调整规则的任务退出最终留出集。

<a name="训练框架与调优系统的联调接口"></a>

### 4.7 首轮 Benchmark 的实施顺序

![具身训练框架与 RSI 共用任务定义、启动接口与评测记录](figures/tracks.svg)

*图 19　训练框架与 RSI 的并行开发及联调节点*

| 阶段 | 首轮交付 | 进入下一阶段的条件 |
| --- | --- | --- |
| 先校准判题器 | 用 E02 交付正确重放和错帧、错掩码、错误归约、漏更新四类故障样例。 | 正确版本通过，各类故障在对应环节被拒绝，记录漏判与误拒。 |
| 再冻结首题 | 训练端交付 GR00T 配方、资产摘要、运行命令和各卡监督计数。评测端完成 B1、B2 对齐与计时标定。 | 基线可复跑，数值容差、策略门槛、计时波动和预算有实测依据，隐藏验收独立运行。 |
| 接入自动搜索 | 智能体提交候选、诊断依据、代码差异、资源消耗和失败记录。 | 独立端能从同一状态复现一次接受或拒绝决定，并给出合格候选的正式分数。 |
| 扩展到跨任务评测 | 加入 OpenWAM-α 与 Cosmos 负载，冻结经验库和工作流后启用两道留出题。 | 为递归对照另留未反馈的任务或负载，分别报告程序加速、经验迁移和流程改进。 |

[当前进度](STATUS.md)仍处于首题标定阶段。已有配方和历史回归记录可用于构造试验，尚无正式具身加速成绩或递归改进结论。
