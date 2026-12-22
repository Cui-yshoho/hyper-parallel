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

### 3.1 框架分层与职责

具身训练框架面向动作预测、视频预测及视频与动作联合预测，统一组织数据加载、模型构建和分布式训练。不同模型通过[模型适配层](../../../hyper_parallel/models/embodied.py)定义采样窗口、分支依赖、注意力掩码和损失计算方式。并行策略依据这些约束确定样本、参数和序列在设备间的分布。

HyperParallel 提供[设备网格与参数分片](../../../hyper_parallel/__init__.py)、[上下文并行](../../../hyper_parallel/core/context_parallel/context_parallel.py)等通用能力。RSI 负责在多轮训练试验之间生成和筛选候选策略，评测方法见[第四章](#任务配置与调优流程)。

**通用 AutoModel 与具身配方的并行路径**

[Trainer](../../../hyper_parallel/trainer/base.py#L389-L405)将分布式配置传给配方指定的模型构建函数。判断模型可用的并行方式，需要同时核对构建函数、运行时设备网格和模块分片边界。

| 构建路径 | 并行策略如何生效 | 适用范围 |
| --- | --- | --- |
| [HyperAutoModel](../../../hyper_parallel/models/_transformers/auto_model.py#L479-L501) | [分片规划器](../../../hyper_parallel/models/_transformers/model_builder.py#L252-L295)按 TP、CP、EP 配置生成布局，再按配置[应用 FSDP2](../../../hyper_parallel/models/_transformers/model_builder.py#L727-L747)。 | 支持在模型适配和网格约束允许时组合多维并行。FSDP2 负责模型状态分片，是否切分序列由 CP 配置和注意力实现决定。 |
| [具身配方的原生构建函数](../../../hyper_parallel/models/embodied.py#L269-L331) | `build_embodied_model` 调用 `build_data_parallel_model`，检查 `dp_size == dp_shard_size == world_size`。多进程时调用 `FSDP2Manager.parallelize`。 | 本分支 [GR00T](../../../hyper_parallel/models/groot_n17/recipes/libero_spatial.yaml#L1-L5)、[π0.5](../../../hyper_parallel/models/pi05/recipes/libero_spatial.yaml#L1-L6)、[Fast-WAM](../../../hyper_parallel/models/fastwam/recipes/libero_spatial.yaml#L1-L7) 和 [OpenWAM-α](../../../hyper_parallel/models/openwam_alpha/recipes/libero.yaml#L1-L8) 示例选择此路径。该检查限制这些配方直接启用 CP、TP 或 PP，但保留了多卡 FSDP2 分片能力。 |

以 8 卡为例，按[网格计算规则](../../../hyper_parallel/distributed/mesh.py#L104-L128)，TP=PP=1、CP=2 时 DP=4，FSDP 分片度可取 8。该组合满足通用拓扑的整除条件，但在上述原生构建函数中，DP=4 不满足全局进程数为 8 的检查。接入时应复用通用并行规划，补齐模型分片规则和输入布局，不能仅修改分片度。

<a name="视频帧与动作序列的时序校验"></a>
<a name="重叠窗口的数据复用"></a>

### 3.2 并行策略与典型模型

| 技术方向 | 典型模型与训练特征 | Hyper 现有入口 | 框架设计 |
| --- | --- | --- | --- |
| [异构数据处理与跨卡负载均衡](#异构数据处理与跨卡负载均衡) | OpenWAM-α 的双相机视频与动作采样频率不同 | [轨迹窗口](../../../hyper_parallel/data/embodied/trajectory.py)、[分布式负载均衡](#轨迹窗口负载均衡) | 以完整轨迹窗口为分配单位，按读取与计算开销均衡各卡负载，复用重复访问的源帧 |
| [异构子模型协同并行](#异构子模型的分片与设备分配) | GR00T 动作头读取主干输出，Praxis-1 动作专家依赖多层视频特征 | [策略模型封装](../../../hyper_parallel/components/modules/policy.py)、[参数分片](../../../hyper_parallel/__init__.py) | [按分支配置分片与特征传输](#子模型分片与调度) |
| [时空长序列并行](#时空长序列并行) | Cosmos 视频序列长度随帧数和分辨率增长 | [ContextParallel](../../../hyper_parallel/core/context_parallel/context_parallel.py#L425-L448)、[fully_shard](../../../hyper_parallel/__init__.py) | [按时空位置切分序列，组合 CP 与参数分片](#视频序列并行) |
| [混合注意力并行](#混合注意力并行) | Fast-WAM 首帧模式与 OpenWAM 双向模式的跨分支可见范围不同 | [注意力并行接口](../../../hyper_parallel/core/context_parallel/context_parallel.py#L499-L526) | [按掩码分配查询块与通信范围](#混合注意力调度) |

现有接口的覆盖范围与模型适配进度见[项目状态](STATUS.md)。[OpenWAM-α 技术案例](OPENWAM_CASE.md)给出轨迹窗口、联合注意力和验证条件的具体分析。

<a name="轨迹窗口负载均衡"></a>

### 3.3 从长序列负载均衡到具身轨迹调度

HyperParallel 已支持在数据并行（DP）组内按样本计算成本分配数据。具身训练可复用分配算法、按索引读取和异步预取机制，需补充轨迹窗口元数据与视频处理成本估计。[OpenWAM-α 的 LIBERO 配方](../../../hyper_parallel/models/openwam_alpha/recipes/libero.yaml#L66-L97)已通过 `TrajectoryWindow` 组织双相机视频、状态与动作，当前使用固定组批，尚未启用 `dataloader.load_balance`。

**长序列为何需要按成本均衡**　若各样本独立计算因果注意力，一张卡处理一条 8,192 token 的序列，另一张卡处理两条 4,096 token 的序列，两卡的 token 总数相同，前者的注意力平方项约为后者的两倍。该比例仅描述注意力计算量，整步耗时还取决于线性层、数据读取与通信。

| 环节 | 可复用的 HyperParallel 实现与条件 | 具身训练需扩展的部分 |
| --- | --- | --- |
| 成本估计 | [成本模型](../../../hyper_parallel/distributed_data/cost_model.py#L42-L91)根据样本元数据估算工作量。因果注意力可按长度平方估算，[默认模型](../../../hyper_parallel/distributed_data/cost_model.py#L249-L275)计入主干线性层和有效注意力区域，未计入 ViT、VAE，也未单独估算 Indexer。 | 按视角数、帧数、分辨率和动作步数记录工作量。分别测量解码、视觉编码、视频与动作分支耗时，按实际重叠情况估算训练等待时间。 |
| 跨卡组批 | [默认贪心算法](../../../hyper_parallel/distributed_data/balancing_algorithm.py#L221-L292)优先分配高成本样本，再选取[两个 Pack 重新分配](../../../hyper_parallel/distributed_data/balancing_algorithm.py#L434-L480)。双 Pack 优化要求每轮每卡一个 Pack、至少两个未超限的 Pack，且未设置额外容量预算。 | 以完整轨迹窗口为最小分配单位，保持各视角、状态和动作配对。混合形状时先按帧数、分辨率等兼容条件分桶，再在桶内均衡。额外容量约束下需扩展双 Pack 检查或退回普通贪心。 |
| 按索引读取 | [原生采样器路径](../../../hyper_parallel/data/batching/build_dataloader.py#L237-L277)要求可按索引访问的数据集、设备网格和 PP=1。默认先取样再提取元数据。开启 `metadata_mode` 并提供与样本索引一一对应的 `dataset.metadata` 后，[目标卡按计划直接读取](../../../hyper_parallel/distributed_data/native_source.py#L344-L365)，省去跨卡交换样本载荷。 | 建立轨迹编号、时间戳、相机和源帧索引的映射。相邻窗口尽量分配到同一读取进程，复用增强前的解码帧，保留各窗口独立的随机增强。 |
| 取数与训练重叠 | 启用均衡后，[独立数据进程](../../../hyper_parallel/distributed_data/process_data.py#L182-L242)以主机双缓冲组织读取、规划与组批。训练进程通过[独立复制流](../../../hyper_parallel/distributed_data/device_prefetch.py#L178-L218)异步传输数据到设备，默认预取一个微批。 | 根据视频解码耗时、主机内存和显存占用调整预取深度。若增加缓存未缩短步时，保留较浅的预取配置。 |

**OpenWAM-α 验证方案**　每路相机在 32 个动作步内按 4 步间隔取 9 帧。固定形状下，各窗口的主干计算量接近，随机访问视频的解码开销仍可能不同。以原配方为基线，分别对照在线提取与离线元数据直读、仅按主干计算量与加入解码成本的分配策略、关闭与开启双缓冲预取。固定每个优化步的样本集合与随机种子，核对轨迹边界、源帧时间戳、动作坐标、补齐掩码、全局有效监督数和断点恢复后的样本顺序。记录各卡取数等待、重复解码帧数、未被计算覆盖的 H2D 时间和端到端步时。若重排增加随机读取开销且步时无改善，保留原采样顺序。

<a name="子模型分片与调度"></a>

### 3.4 异构子模型协同并行

[GR00T N1.7 配方](../../../hyper_parallel/models/groot_n17/recipes/libero_spatial.yaml#L1-L32)将主干和动作头封装为一次策略调用。上游策略直接调用内部模型的 `forward`，因此配方设置 `root_only: true`，指定 FSDP2 在根模块统一收集参数。该选项决定收集边界。[配方默认分片度为 1](../../../hyper_parallel/models/groot_n17/recipes/libero_spatial.yaml#L67-L74)，只有运行时启用多卡分片才会发生跨卡参数收集。若要让主干和动作头独立分片，首先要确认两者的调用能触发各自的参数收集与释放。

| 环节 | 可复用的 HyperParallel 实现与条件 | 具身训练需扩展的部分 |
| --- | --- | --- |
| 模块分片 | [FSDP2Manager](../../../hyper_parallel/distributed/_builder/fsdp_adapter.py#L801-L845)支持按根模块或选定子模块组织分片。[具身构建入口](../../../hyper_parallel/models/embodied.py#L295-L331)要求全部进程属于同一数据并行分片组。 | 先在同一组内验证主干、动作头独立收集参数。跨组执行还需为各分支分配设备，明确参数归属、梯度同步组和执行顺序。 |
| 特征与梯度 | [策略封装](../../../hyper_parallel/components/modules/policy.py#L100-L124)保留原生策略的前向与损失计算，可作数值对照。 | 按接收层记录特征形状、样本顺序和使用时刻。对第 1.2 节 Praxis-1 的八处特征连接，按消费顺序发送。动作损失需更新主干时，反向汇总各连接的梯度。 |
| 损失归约 | [监督计数接口](../../../hyper_parallel/components/losses/model_output.py#L100-L125)按掩码统计 GR00T 有效动作元素。 | 跨组传递损失和计数时，每份监督只计一次。按全局有效元素数加权，避免不同分支的副本重复参与归约。 |

**GR00T 验证方案**　固定全局批次和可训练参数，依次比较根模块分片、同组分层分片和跨组执行。核对主干与动作头的梯度及一步更新，分别记录参数收集、特征传输、分支等待和峰值显存。若跨组等待抵消计算收益，保留同组分片。Praxis-1 用于分析多层依赖，尚未在本分支验证。

<a name="视频序列并行"></a>

### 3.5 时空长序列并行

按第 4.3 节的分块假设，Cosmos Bridge 短窗口有 1,280 个视频位置，扩展窗口有 75,600 个。参数分片可降低每卡模型状态占用，单个长视频产生的激活仍需沿序列切分。HyperParallel 已提供上下文并行（CP）通信接口，接入具身配方还需将视频位置、条件和监督目标映射到同一分片。

| 环节 | 可复用的 HyperParallel 实现与条件 | 具身训练需扩展的部分 |
| --- | --- | --- |
| 序列切分 | [ContextParallel](../../../hyper_parallel/core/context_parallel/context_parallel.py#L425-L455)支持 Ulysses、局部查询配合全量 K/V，以及两者的混合方式。Ulysses 子组大小须整除相应注意力头数。 | 为每个位置保留样本、视角、时间和空间坐标。视频分块、位置编码、噪声与监督掩码按相同索引切分。首帧条件可复制，动作按原时间区间关联。 |
| 通信与显存 | [布局转换](../../../hyper_parallel/core/context_parallel/context_parallel.py#L385-L423)在序列维与头维间交换数据，或沿序列维收集 K/V。前者增加全交换通信，后者保留完整 K/V。 | 按实测峰值显存与通信等待选模式。头数不可整除时改用较小的 Ulysses 子组或收集 K/V，序列补齐位须同时排除在注意力和损失之外。 |
| 与参数分片组合 | [具身模型构建](../../../hyper_parallel/models/embodied.py#L269-L330)可复用模型加载和参数分片流程，第 3.1 节所述原生构建路径需要适配 CP 网格。 | 扩展设备网格和采样逻辑，让同一 CP 组取得同一窗口，再切分位置。按有效预测位置归约损失，核对参数梯度的同步范围与缩放。 |

**Cosmos 验证方案**　先用能在单卡运行的短窗口，对照 CP=1 与 CP=2 重组后的逐位置输出、梯度和参数更新，再对长窗口测量每卡峰值显存、通信等待和有效视频位置吞吐。短窗口若通信开销更高，沿用 CP=1。长窗口单独报告可运行规模和步时，不能用不同长度的两次运行计算加速比。

<a name="混合注意力调度"></a>

### 3.6 混合注意力并行

第 1.4 节的两种模式对同一条通信有不同要求。Fast-WAM 首帧模式下，动作查询无需读取未来视频的键和值（K/V）。OpenWAM Mutual 模式下，动作与未来视频相互可见，按分支分卡时两个方向都需交换特征。仅按序列长度均分无法反映这种差异。

| 环节 | 可复用的 HyperParallel 实现与条件 | 具身训练需扩展的部分 |
| --- | --- | --- |
| 注意力入口 | [ContextParallel.apply](../../../hyper_parallel/core/context_parallel/context_parallel.py#L473-L526)在注意力模块上注册钩子，按参数位置或名称识别 Q、K、V。[OpenWAM 配方](../../../hyper_parallel/models/openwam_alpha/recipes/libero.yaml#L1-L8)在联合前向中调用投影。 | 在投影完成后的联合注意力调用处暴露 Q、K、V 和全局位置，保留各分支输出的拆分顺序。直接调用函数时需增加模块封装或显式通信。 |
| 计算分配 | [首尾查询交换](../../../hyper_parallel/core/context_parallel/context_parallel.py#L455-L471)仅适用于 `ulysses_degree=1`，可作为负载均衡对照。 | 从原始掩码区分完全可见、部分可见和完全屏蔽的块。按实际内核耗时分配查询块，部分可见块保留逐元素掩码。 |
| 跨卡通信 | [完整 K/V 收集](../../../hyper_parallel/core/context_parallel/context_parallel.py#L580-L612)可作为保留原始掩码的参考路径。 | 仅在整块不可见时省去对应传输。一个查询块访问多卡 K/V 时统一计算 Softmax 归一化因子，反向将各处贡献累加回源分片。 |

**双模式验证方案**　固定输入、噪声和随机状态，分别对照原始联合注意力的输出与梯度。单独扰动未来视频的 K/V，Fast-WAM 首帧模式的动作输出应保持不变。Mutual 模式则要复现参考实现对该扰动的响应。记录最慢卡注意力耗时、通信字节数和整步耗时。若块划分或通信合并开销过高，回退到完整 K/V 路径。

<a name="任务配置与调优流程"></a>

## 4 具身训练 RSI 与 Benchmark 设计

### 4.1 研究智能体架构与 HyperInfraRSI 控制器

#### 4.1.1 研究智能体架构与递归自改进

以“降低视频训练等待时间”为例，修改预取代码、更新诊断技能和改写生成诊断策略的程序，分别改变训练程序、智能体的工作方法和改进方法本身。区分这些架构的关键是跟踪**一次试验后，哪个组件被更新，谁在下一轮使用它**。

| 公开系统与架构来源 | 候选生成与反馈路径 | 下一轮继承的对象 | 对 Hyper 的启发 |
| --- | --- | --- | --- |
| [Google DeepMind · AlphaEvolve，图 2](https://arxiv.org/html/2506.13131v1#S2) | 从程序库抽取已有解，模型生成代码差异，评估器执行并打分，结果写回程序库。 | 候选程序与分数。搜索器可以保持不变。 | 同时保存低显存和高吞吐方案，按硬件与输入形状选择起点。 |
| [阿里通义 · AgentEvolver，图 2](https://arxiv.org/html/2511.10395v1) | 智能体探索环境生成任务，检索经验引导探索，将结果归因到具体决策，再训练策略。 | 经验与更新后的智能体策略。 | 将失败定位到采样、通信或数值检查步骤。自动生成的故障样例仅用于开发。 |
| [Microsoft Research · SkillOpt，图 1、2](https://www.microsoft.com/en-us/research/blog/skillopt-agent-skills-as-trainable-parameters/) | 固定执行模型，优化模型从运行轨迹提出有限的技能文本改动，验证分数提高才采纳。 | 通过验证的技能版本及被拒改动的反馈。 | 将“先检查设备等待，再调预取深度”作为可单独回滚的诊断规则。 |
| [Meta FAIR 等 · DGM-Hyperagents，图 1](https://arxiv.org/html/2603.19461v1) | 任务智能体执行任务，元智能体可同时改写任务智能体与自身修改程序。评测后的版本进入档案，供后续选择。 | 执行程序和改进程序均可演化。 | 分别记录训练候选与修改规则的父版本，定位收益来自哪一层。 |
| [Weco AI · AIDE²，图 1](https://arxiv.org/html/2609.26457v1) | 外层提出研究智能体代码改动，内层让候选智能体实际优化一组研发任务，按独立评分筛选。 | 被接受的研究智能体继续参与下一轮自我修改。 | 用多道留出题的达标率和总卡时评价新流程，避免用单题最优吞吐替代研究效率。 |

前三种架构展示程序搜索、策略训练和技能优化。后两种将产生改进的方法也纳入修改范围。第 4.6 节的新旧流程配对实验可验证一次流程改进。要验证递归性，还需让入选版本继续提出下一代修改，在相同累计预算下与始终使用初始修改程序的对照组比较，并保留未参与选择的最终验收题。

#### 4.1.2 HyperInfraRSI 的执行与验收边界

[独立 HyperInfraRSI 仓库](https://github.com/mindspore-ai/hyper-infrarsi#architecture)由当前智能体会话选择试验、管理作业，编译器将前向、损失和梯度捕获到计算图中，经并行、重计算和通信等变换生成可执行程序。[任务方验收入口](https://github.com/mindspore-ai/hyper-infrarsi/blob/main/infrarsi/harness/README.md)对原实现与一个提名候选做独立比较。下文的控制器来自 HyperParallel 的历史快照，两处代码分别提供执行与评测参考，尚未在具身配方中联调验证。

[HyperInfraRSI 论文图 1 与表 1](https://arxiv.org/html/2612.05885v1)给出了一个与具身数据供给直接相关的案例。Qwen2.5-VL-3B 已配置后台预取，但视觉语言训练入口绕过了预取器。接通实际调用路径后，诊断运行中的取数等待中位数从 313 毫秒降至不足 1 毫秒。关闭性能采集独立复测，完整训练的监督 token 吞吐提高 8.04%。这是论文中的多模态训练结果，具身任务需另测。

论文中的规划智能体提出改动，组件控制器筛选局部实现，训练控制器验证完整更新。下表以[上游控制器快照](https://github.com/mindspore-ai/hyper-parallel/tree/654449c7e/.agent/skills/mfu-riser)为准，列出接入本分支需要补齐的部分。

| 上游代码 | 可复用能力 | 具身训练需要补齐 |
| --- | --- | --- |
| [mfu_riser.py](https://github.com/mindspore-ai/hyper-parallel/blob/654449c7e/.agent/skills/mfu-riser/scripts/mfu_riser.py) | 初始化、执行候选、恢复中断、记录试验与学习结果 | 将题目绑定到配方、启动命令和初始化快照，每轮恢复训练状态并核对各卡版本 |
| [audit_rank_steps.py](https://github.com/mindspore-ai/hyper-parallel/blob/654449c7e/.agent/skills/mfu-riser/scripts/audit_rank_steps.py) | 审计各卡记录、微批覆盖及工作量 | 追加轨迹与相机索引、监督计数、视频和动作分支执行证据。对并行副本去重 |
| [riser_contract.py](https://github.com/mindspore-ai/hyper-parallel/blob/654449c7e/.agent/skills/mfu-riser/scripts/riser_contract.py) | 校验测量结果，`decide` 按模型算力利用率（MFU）相对当前最佳值的变化及噪声带作决定 | 将独立质量验收和相对固定基线的吞吐评分接到候选筛选流程，保留 MFU 作诊断 |
| [试验归档与复盘](https://github.com/mindspore-ai/hyper-parallel/blob/654449c7e/.agent/skills/mfu-riser/SKILL.md) | 保存历史、源码、测量结果及复用经验 | 记录经验成立的条件和失效反例，隔离留出题，分别评估经验与流程变化 |

[论文中的 Qwen3-30B-A3B 实验](https://arxiv.org/html/2612.05885v1)将上下文从 16K 增至 32K，每个 token 的注意力计算量随之增长，MFU 从 28.02% 升至 36.10%，有效吞吐反而下降。具身题同样需要锁定相机数、帧数和动作长度，避免把计算量变化误判为加速。

搜索阶段以当前最快的合格实现为下一轮修改起点。正式评测以固定版本的 Hyper 训练实现（B2）为基线，保证各轮加速比可比。

<a name="具身评测题"></a>

### 4.2 评测任务与验收条件

评测任务固定参考实现、训练工作量、设备预算和可修改范围，开发样本与验收样本相互隔离。[首轮评测](rsi-tasks/README.md)拟先通过错误注入检验判题器，再标定 GR00T 性能基线。以下任务均处于设计阶段。

| 任务与用途 | 允许研究的改动 | 必须拦截的错误 |
| --- | --- | --- |
| E02 · GR00T 判题回归，不计分 | 让已知正确实现和单一故障版本走相同检查 | 动作错一帧、掩码错误、归约分母错误、跳过更新 |
| [GR00T 首题](rsi-tasks/GR00T-DRAFT.md) · 策略训练 | 解码预取、主干与动作头调度、参数分片 | 遗漏相机、改变可训练参数、策略失效 |
| OpenWAM-α · 双路训练 | 跨批帧复用、编码器驻留、联合注意力分片 | 尾帧补齐错误、缺失视频损失、改变既定掩码 |
| FastWAM 与 π0.5 · 两道留出题 | 在冻结搜索方法后分别运行，检验经验能否跨模型复用 | 前者检查未来帧泄漏，后者检查动作计数和随机过程 |
| Cosmos Bridge · 视频扩展 | 长序列切分、重计算、通信重叠 | 减少帧数、改分辨率、忽略动作条件 |

<a name="动作条件视频预测"></a>
<a name="视频序列长度的计算口径"></a>

### 4.3 视频预测任务的工作量定义

[Bridge 示例](https://github.com/nvidia-cosmos/cosmos-predict2.5/blob/main/docs/post-training_video2world_action.md)使用 13 帧、256 × 320 的视频窗口，配对 12 步七维动作。固定首帧、动作区间和噪声后，比较同一预测目标下的训练耗时。

![视频帧、动作和噪声构成一次训练更新](figures/video-step.svg)

*图 12　动作条件视频预测的训练过程示意*

按首帧保留、时间压缩 4 倍、空间压缩 8 倍、空间分块 2 × 2 估算，13 帧对应 4 × 16 × 20 = **1,280** 个视频位置。若扩展到 81 帧、720 × 1,280，则为 21 × 45 × 80 = **75,600**。三路独立编码后拼接才会达到 226,800。两种分辨率应分别建题，以实际分块张量核定长度。

<a name="autoresearch-单智能体实验闭环"></a>
<a name="多智能体优化与独立评测"></a>

### 4.4 候选方案筛选与独立评测

![任务定义、智能体、集群和独立评测](figures/system.svg)

*图 13　拟议的具身调优流程。单智能体和多智能体共用评测端。*

OpenWAM 跨批缓存实验按读取进程记录重复请求率、实际解码量和最慢卡取数等待时间。源帧或动作区间不一致的候选直接淘汰。若解码量下降而步时变化仍在基线波动范围内，则通过执行时间线核查数据准备与计算的重叠程度。搜索阶段仅使用开发集诊断结果。

<a name="独立复测与对照实验"></a>

<a name="评测条件与质量门槛"></a>

### 4.5 基线标定与独立复测

GR00T 以官方实现 B0 确定动作语义，以独立 LeRobot 训练 B1 验证学习效果，再将通过对齐的 Hyper 实现冻结为 B2。[现有冒烟脚本](../../../scripts/smoke_groot_n17.py)与 Hyper 共用部分构建逻辑，[配方](../../../hyper_parallel/models/groot_n17/recipes/libero_spatial.yaml)仅设置一次更新且关闭存档。首步重放可定位差异，完整训练、保存恢复和闭环评测仍需补齐。

![只读评测环境、候选验收和独立复测](figures/grading.svg)

*图 14　候选通过质量检查后，在独立环境中复测性能*

按[验收协议](ACCEPTANCE.md)逐级核对输入、数值、参数更新、学习曲线和策略效果。GR00T 用相同任务及初始状态配对评测 LIBERO，预先登记最低可用水平与非劣效界值。视频题另评留出预测误差及打乱动作后的敏感性。若参考模型也无法区分动作，先修订该项测试。证据不足的候选须补测。

固定全局有效样本数和更新次数，重复分片只计一次。独立进程依次执行 B2 前测、候选 A、B2 后测。预热后关闭诊断探针，计入取数、全部累积微步、同步和参数更新，按最慢卡取时。

**单组加速比 =（B2 前测耗时 + B2 后测耗时）÷（2 × A 耗时）。** 例如前后测为 119 和 121 秒，候选为 100 秒，得 1.20 倍。跨组报中位数和范围，漂移过大的组按预登记规则重测。质量是准入条件，唯一计分项为合格训练吞吐加速比。

<a name="训练校验与自动优化对照实验"></a>

### 4.6 程序加速、经验复用与工作流改进的对照实验

| 研究问题 | 固定条件与分组 | 判断依据 |
| --- | --- | --- |
| 错误检出能力 | 同一批正确和故障版本，对比形状与短程损失检查、增加时序和更新检查两组 | 逐类报告漏判、误拒、检查耗时与避免的长训卡时 |
| 多智能体分工收益 | 同一初始代码、允许改动范围和总卡时，比较人工、单智能体、固定分工多智能体，均无跨任务历史 | 比较最佳合格吞吐、达标率与达标卡时，单列人工投入及模型调用成本 |
| 历史经验迁移 | 固定多智能体流程，比较无历史、直接复用、按瓶颈筛选。后两组使用同一历史库 | 先换缓存条件，再分别测 FastWAM 和 π0.5。前者只支持模型内结论 |
| 工作流自改进 | 允许系统根据开发题复盘改写诊断顺序或候选选择规则。冻结后用相同历史、智能体、工具、预算和起点配对比较新旧流程 | 在独立未见题上比较达标率和总成本，计入工作流生成与验证开销 |

首轮六周优先完成前三项可开展的实验。外层工作流实验需另留未见任务或负载，避免再次使用已反馈结果的测试集。每组事先固定重复次数、种子、目标和预算。并行试验按各作业占用卡数乘时间求和，失败和超时同样计入。报告未达标次数，避免只统计成功运行。

<a name="训练框架与调优系统的联调接口"></a>

### 4.7 训练框架与调优系统的联调接口

![具身训练框架与 RSI 共用任务定义、启动接口与评测记录](figures/tracks.svg)

*图 15　训练框架与 RSI 的并行开发及联调节点*

首轮接口联调采用 GR00T 正确重放与 E02 故障注入用例。下表列出各组件拟交付的数据及验收条件。

| 交付方 | 每轮交付内容 | 进入下一阶段的条件 |
| --- | --- | --- |
| 任务维护者 | 题目版本、基线提交、权重和数据摘要、允许改动范围、设备与预算 | 参考实现可重放，隐藏验收与候选目录隔离 |
| Hyper 训练端 | 启动命令、各卡源码版本、样本与监督计数、分支执行记录、恢复点 | 可从同一状态启动，并可复核一次完整更新 |
| 独立评测端 | 每级通过、失败或证据不足的判定，基线前后测、候选耗时与波动 | 已知故障被拒绝，正确候选通过，未决结果不发布 |
| RSI 控制器 | 候选差异、诊断依据、失败成本、经验适用条件与工作流版本 | 能复现一次保留或回滚决定，且不向搜索暴露隐藏样本 |
