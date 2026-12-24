# 具身训练技术对照与实验设计

多视角视频、机器人状态与动作轨迹需要按时间对齐。联合预测视频和动作时，长序列增加了显存压力，分支间的特征依赖又影响跨卡通信。本文结合公开实验和 HyperParallel 的四套具身训练配方，分析性能瓶颈，提出并行方案与自动优化评测方法。

[1 技术洞察](#公开实验与性能瓶颈) · [2 模型、数据与训练生态](#具身模型与并行依赖) · [3 框架总体设计](#数据处理与一致性检查) · [4 具身训练 RSI](#任务配置与调优流程)

<a name="公开实验与性能瓶颈"></a>

## 1 具身训练 AI Infra 技术洞察

| 训练场景 | 性能瓶颈 | AI Infra 能力需求 |
| --- | --- | --- |
| 多模态轨迹与多视角视频 | 采样频率不同，预处理开销和各卡负载差异大 | 多模态数据按时间窗口联合切分、预处理与训练重叠、跨卡动态组批 |
| 视频与动作联合训练 | 分支耗时不均，动作预测依赖多层视频特征 | 分支独立分片、按负载分配算力、跨层通信调度 |
| 长时间窗口与多传感器联合建模 | 单个片段可达百万级序列长度 | 上下文并行与参数分片协同 |
| 视频与动作混合注意力 | 不同位置可读取的特征范围不同，等长切分可能造成负载不均 | 按有效计算量切分、按特征依赖通信 |

<a name="异构数据处理与跨卡负载均衡"></a>

### 1.1 异构数据处理与跨卡负载均衡

<a name="传感器时间对齐"></a>

#### 1.1.1 传感器时间对齐

在自动驾驶训练中，相机和激光雷达以不同频率采样。若直接按序号配对，两路观测会逐渐错开。

![相机与激光雷达采用不同时间采样率，橙色虚线标出共同时间点](figures/cosmos3-sensors-fig19.png)

*图 1　相机与激光雷达的采样时间线 · [Cosmos Sim，图 19](https://research.nvidia.com/labs/cosmos-lab/cosmos-simulation/technical-report.pdf#page=45)*

相机每秒采集 30 帧，编码后每秒保留 7.5 个特征时间点。激光雷达每秒扫描 10 次。第 0.4 秒对应相机特征 C₃ 和激光雷达扫描 L₄。

<a name="多视角视频预处理"></a>

#### 1.1.2 多视角视频预处理

LoongForge 将 Cosmos 3 的[三视角图像增强、缩放和拼接](https://github.com/baidu-baige/LoongForge/blob/22cf0d11b63ae96597d90f76de46afcb9b30f35b/loongforge/data/embodied/cosmos3/transforms/cosmos3_preprocessor.py#L85-L98)等计算密集操作从 CPU 移至 GPU。

![LoongForge 图 A16：取批阶段占训练步时的比例从 45% 降至 5%](https://arxiv.org/html/2611.25460v1/fig_cosmos3_preprocessing.svg)

*图 2　预处理位置对取批耗时的影响 · [LoongForge，图 A16](https://arxiv.org/html/2611.25460v1#A1.F16)*

在这组实验中，取批耗时占单步训练时间的比例从 **45% 降至 5%**。

<a name="跨卡组批与负载均衡"></a>

#### 1.1.3 跨卡组批与负载均衡

各卡独立选取数据时，处理图像的卡往往要等处理视频的卡。图 3a 右侧第 4 步中，四张卡同步选择 720p 视频，再各自抽取不同片段。

![四卡组批对照，优化前每步混合不同负载，优化后每步处理同类数据](figures/cosmos3-batch-comparison.svg)

*图 3a　同一批样本的两种分配方式（示意）。每行是一个训练步，颜色代表数据类型，字母区分同类样本。*

![Cosmos 3 图 12，各数据流独立预取，各卡同步选择数据流](figures/cosmos3-loader-fig12.png)

*图 3b　[Cosmos 3，图 12](https://arxiv.org/pdf/2606.02800v4#page=38)　各数据流独立预取，各卡同步选择数据流并在本地采样组批。*

相比各卡独立选择数据流，跨卡同步选择使 Cosmos 3 的[端到端训练吞吐提高 **54%**](https://arxiv.org/pdf/2606.02800v4#page=39)。

> **结论**　多路观测与动作需要按时间对齐，不同轨迹窗口的处理开销也有差异。AI Infra 需支持**按时间窗口联合切分多模态数据**，让视频预处理与训练重叠，并按各窗口的预计耗时跨卡动态组批。

<a name="异构子模型的分片与设备分配"></a>

<a name="12-异构子模型的分片与设备分配"></a>

### 1.2 异构子模型协同并行

<a name="大小脑架构与计算负载差异"></a>

#### 1.2.1 训练特点：分支负载与跨层依赖

视觉语言或视频主干（大脑）提取场景特征，动作专家（小脑）据此预测动作。两者的参数量可以相差数十倍。

| 模型 | 主干（大脑） | 动作专家（小脑） | 主干与动作专家参数量之比 |
| --- | --- | --- | ---: |
| [π₀，第 5 页](https://arxiv.org/pdf/2410.24164#page=5) | 视觉语言模型 3B | 300M | 约 10 倍 |
| [Praxis-1，表 14](https://arxiv.org/html/2612.04352v1#A2.T14) | 视频主干 26.9B | 314M | 约 86 倍 |

Praxis-1 的动作专家仅占两分支总参数量的 **1.15%**。在第二阶段的 768 卡训练中，[每步训练耗时 6.9 秒，其中动作专家耗时 0.9 秒](https://arxiv.org/pdf/2612.04352v1#page=32)，占约 **13%**。按参数量分卡会低估动作分支的负载。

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
| [Praxis-1](https://arxiv.org/pdf/2612.04352v1#page=32) | 视频主干采用混合分片数据并行（HSDP），组内 64 路分片。动作专家单独分片，分片数未披露 | 结合跨层通信重排等优化，每个训练进程比 FSDP2 基线少用 **5.7 GB** 显存 |

![Praxis-1 表 11 第二阶段，末行为延迟跨副本梯度同步的独立对照](figures/praxis-1-table11-stage2.png)

*图 5　[Praxis-1 表 11](https://arxiv.org/html/2612.04352v1#S10.T11) 末行单独测试梯度同步。在 32 张 H100 上，分片组内每个微步仍归约梯度，两个副本之间每次参数更新前只同步一次，吞吐提高 **6%**。*

<a name="异构设备分配"></a>

> **结论**　主干与动作专家的参数量之比难以反映实际负载。AI Infra 需支持**按分支独立配置分片策略**，根据计算耗时和显存需求分配算力，并按跨层依赖调度前向特征传输和反向梯度通信。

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

表中长度以 token 为单位。[双臂操作训练](https://research.nvidia.com/labs/cosmos-lab/cosmos-simulation/technical-report.pdf#page=24)的窗口最长 901 帧，编码方式不同，不能直接按帧数换算序列长度。

#### 1.3.2 公开实践：序列切分与参数分片

Cosmos 的[多传感器驾驶训练](https://research.nvidia.com/labs/cosmos-lab/cosmos-simulation/technical-report.pdf#page=96)在 GB200 上采用 32 路上下文并行（CP）切分长序列，结合 64 路 FSDP 分摊参数、梯度与优化器状态。

> **结论**　从机器人操作到多传感器驾驶训练，单样本序列长度覆盖万级到百万级 token。AI Infra 需支持**上下文并行与参数分片协同**，分别降低长序列激活和模型状态的单卡显存占用。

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

[Praxis-1 表 11](https://arxiv.org/html/2612.04352v1#S10.T11)在 64 张 H100 上分别测量了两个训练阶段相对各自基线的吞吐提升。

| 训练阶段 | 优化方式 | 训练吞吐相对各自基线 |
| --- | --- | ---: |
| 视频训练 | 需要计算的注意力块中约 90% 完全可见，直接跳过块内逐项掩码判断 | **1.57 倍** |
| 视频与动作联合训练 | 将多组动作的注意力计算合并到一次 FlexAttention 调用，动作专家单次耗时从约 480 ms 降至 72 ms | **1.48 倍** |

> **结论**　视频与动作的注意力可见范围不同，等长切分仍可能导致负载不均。AI Infra 需在保持原有掩码语义的前提下，**按有效计算量分配查询块，按可见范围传输特征**。

<a name="自动优化与自进化"></a>

### 1.5 AI Infra 自动优化与自进化

#### 1.5.1 训练程序的优化范围

合并解码请求时，每路相机取到的源帧、对应的动作区间和补齐标记必须保持一致。调整分片与通信顺序时，注意力可见范围、梯度路径和损失权重也要保持一致。

#### 1.5.2 AI Infra 自动优化实践

| 项目 | 发布团队 | 公开内容 | 具身训练可借鉴的做法 |
| --- | --- | --- | --- |
| [AutoResearch](https://github.com/karpathy/autoresearch) | Andrej Karpathy | 公开训练脚本、评测函数及智能体实验规则 | 复用记录与回滚流程，测加速时固定训练量 |
| [ForgeTrain](https://github.com/OpenBMB/ForgeTrain) | [面壁智能](https://openbmb.cn/newsroom/forgetrain-ai-written-training-framework)（OpenBMB 发布） | 开源智能体生成的预训练框架，生成工具链列为待发布 | 先核对各层输出，再检查完整参数更新 |
| [ResearchBoost-Agent · RSI-Infra Bench](https://github.com/DAGroup-PKU/ResearchBoost-Agent/tree/bench) | [北京大学 DAGroup](https://github.com/DAGroup-PKU) 等 | 公开 8 道训练加速题及固定判题器，MiniMax M4 参评 | 核对相机覆盖、分支执行与训练量 |
| [RedRSI-Serve](https://github.com/redai-studio/RedRSI-Serve) | 小红书 [RAI Studio · RedRSI 团队](https://arxiv.org/pdf/2612.18163) | 推理服务通过热更新缩短试验周期 | 复用环境，复测前重置权重、优化器和随机状态 |
| [Recurva](https://github.com/LARK-AI-Lab/Recurva) | [香港科技大学（广州）LARK 实验室](https://github.com/LARK-AI-Lab)等 | 内层改训练程序，外层评估并改进优化方法 | 分别记录代码和优化流程的版本 |
| [MiniMax M2.7 自改进实践](https://www.minimax.io/blog/minimax-m27) | MiniMax | 公开[模型仓库](https://github.com/MiniMax-AI/MiniMax-M2.7)及技术文章，未见完整自改进工具链源码 | 将取数、通信诊断经验写成技能，在新任务上复测 |

<a name="自动调优与自进化的技术路线"></a>

#### 1.5.3 从单项调优到跨任务自改进

以视频与动作联合训练为例，延长轨迹窗口会增加视频解码量和序列长度。提高上下文并行度可以减轻单卡显存压力，却可能增加跨卡通信。若视频主干和动作专家分组执行，还需根据注意力掩码判断两组设备要交换哪些特征。

当视频解码与计算充分重叠时，加深预取可能只会增加内存占用。智能体可据此调整搜索顺序，先检查最慢卡是否在等数据，再决定是否调节预取深度。递归自改进（RSI）进一步允许智能体改写生成和筛选优化规则的方法。

> **结论**　具身训练的瓶颈随输入规模和模型结构变化。AI Infra 需**自动优化**数据组批、子模型分工、长序列切分和混合注意力通信，并通过**自进化**改进搜索规则，减少新任务上的重复试验。[第 4.3 节](#训练校验与自动优化对照实验)分别评价训练加速与智能体自改进的效果。

<a name="具身模型与并行依赖"></a>

## 2 具身模型、数据与训练生态

<a name="三类具身模型的训练目标"></a>

### 2.1 典型具身模型架构

以机械臂拿起杯子为例。视觉语言动作模型（VLA）根据画面和指令预测夹爪的运动。动作条件世界模型（WM）根据已知的夹爪动作预测杯子的位置变化。世界动作模型（WAM）联合预测夹爪动作和后续画面。同一模型可以通过改变已知条件和预测目标承担不同任务。

<a name="冻结主干网络下的动作头训练与调度"></a>

#### 2.1.1 视觉语言动作模型（VLA）

![GR00T N1.7 的视觉语言主干、机器人状态编码与动作去噪网络](https://raw.githubusercontent.com/NVIDIA/Isaac-GR00T/main/media/model-architecture.png)

*图 6　[GR00T N1.7 官方架构图](https://github.com/NVIDIA/Isaac-GR00T#readme)*

**GR00T N1.7** 的视觉语言主干（System 2）编码图像和指令。动作头（System 1）采用扩散 Transformer，接收编码后的机器人状态和加噪动作序列，通过交叉注意力读取主干特征，逐步生成连续动作。即使冻结主干，动作头仍需要它的前向输出。

![π0.5 预训练阶段的离散动作表示与后训练阶段的连续动作专家](https://arxiv.org/html/2504.16054v1/Figure_3.png)

*图 7　[π0.5，论文图 3](https://arxiv.org/html/2504.16054v1)　预训练与后训练阶段的动作表示*

**π0.5** 预训练时用 FAST 把连续动作编码为离散 token，与文本等数据共同训练。后训练引入动作专家，通过流匹配学习连续动作块。两个阶段的动作表示和损失不同，吞吐需分开统计。

#### 2.1.2 动作条件世界模型（WM）

**Cosmos-Predict2.5** 的 [Bridge 训练任务](https://github.com/nvidia-cosmos/cosmos-predict2.5/blob/main/docs/post-training_video2world_action.md)用首帧和 12 步已知动作预测后续画面。每步动作对应相邻两帧之间的变化。训练时只计算视频去噪损失。

**Cosmos 3** 在同一网络中支持[三种训练模式](https://arxiv.org/html/2606.02800v4#S2.SS2)，区别在于对未来画面、动作或两者同时加噪。

![Cosmos 3 前向动力学、逆动力学与策略模式中的视频和动作序列](figures/cosmos3-fig4.png)

*图 8　[Cosmos 3，论文图 4（v4，第 10 页）](https://arxiv.org/pdf/2606.02800v4#page=10)　实线框表示已知条件，虚线框表示需要去噪的目标。*

左侧的**前向动力学**对应本节的动作条件世界模型。给定当前画面和后续动作，模型预测未来画面。中间的逆动力学从画面变化推断动作，右侧的策略模式联合预测未来画面和动作。

![Cosmos 3 自回归序列与扩散序列的处理分支、共享注意力及可见范围](figures/cosmos3-fig5.png)

*图 9　[Cosmos 3，论文图 5（v4，第 11 页）](https://arxiv.org/pdf/2606.02800v4#page=11)　左侧为网络结构，右侧为注意力掩码。两张图均保留完整图例，裁去论文正文和原图注。*

在 [Mixture-of-Transformers（MoT）架构](https://arxiv.org/html/2606.02800v4#S2.SS3)中，自回归序列和扩散序列各用独立的归一化层与前馈网络，共享多模态自注意力层。右图每行代表查询位置。自回归部分只能读取自身及之前的自回归位置，扩散部分可以读取两段序列的全部位置。

<a name="视频与动作联合训练的跨设备通信"></a>

#### 2.1.3 世界动作模型（WAM）

**Fast-WAM** 将当前观测和未来帧编码为视频潜变量。训练时，当前观测不加噪，未来视频和动作分别加噪，由 Video DiT 和 Action DiT 各自学习去噪。

![Fast-WAM 的视频与动作编码器、双 DiT 及训练注意力掩码](figures/fastwam-fig2.png)

*图 10　[Fast-WAM，论文图 2，训练部分](https://arxiv.org/pdf/2603.16666v1#page=5)　蓝色表示视频特征，黄色表示动作特征。*

在图 10 的首帧模式下，动作查询只能读取当前观测 `f₀` 和动作序列。未来帧参与视频训练，动作预测无需等待未来帧的去噪结果。

**OpenWAM** 支持视频与动作共用网络、各用独立分支，以及额外接入视觉语言分支。同一种网络结构可以配置不同的注意力掩码。

![OpenWAM 视觉编码器、主干网络组合和四种注意力可见模式](figures/openwam-fig2.png)

*图 11　[OpenWAM，论文图 2](https://arxiv.org/pdf/2609.07398v1#page=5)　下方为网络结构，右上方为四种注意力掩码。*

以双分支为例，Mutual 允许未来视频与动作相互读取。切换到 Isolated 后，两侧仍能读取当前观测，但无法直接读取对方的预测特征。

<a name="数据与模型并行优化方向"></a>

### 2.2 轨迹数据与训练样本

#### 2.2.1 具身训练数据的组成

机器人操作数据通常按轨迹（episode）组织。一条轨迹按时间顺序记录一次任务执行中的环境观测、机器人状态和控制动作。任务指令描述目标，时间戳或步序号将不同来源的记录关联起来。

| 数据类型 | 典型内容 | 训练中的用途 |
| --- | --- | --- |
| 环境观测 | 多视角图像、视频、深度图、点云 | 描述场景及其变化 |
| 机器人状态 | 关节角度、末端位姿、夹爪开合状态 | 描述机器人当前的姿态与运动状态 |
| 控制动作 | 目标关节位置、末端位姿增量、夹爪指令 | 作为动作预测目标或环境变化的已知条件 |
| 任务描述 | 自然语言指令、任务编号 | 指定操作目标 |
| 执行反馈 | 奖励、成功标记、终止信号（如有） | 用于策略学习或任务效果评估 |
| 轨迹元数据 | 轨迹边界、时间戳、采样频率、传感器标识 | 定位记录、对齐各模态数据 |

机器人示范轨迹通常包含状态与动作，纯视频数据也能用于学习场景变化，但缺少动作标注时无法直接监督动作预测。

#### 2.2.2 具身训练数据的组织方式

不同数据集对观测、状态与动作的存储方式不同。训练框架需要先定位同一条轨迹，再按时间关联各路数据。

| 代表方案 | 存储结构 | 数据关联方式 |
| --- | --- | --- |
| [LeRobotDataset v3](https://huggingface.co/docs/lerobot/lerobot-dataset-v3) | [典型目录](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/lerobotdataset-v3/asset1datasetv3.png)中，`data/` 用 Parquet 保存状态、动作和时间戳，`videos/` 按相机保存 MP4 | 多条轨迹可共用文件，`meta/` 记录轨迹边界、字段定义、帧率和归一化统计量 |
| [robomimic 示范数据](https://robomimic.github.io/docs/datasets/overview.html) | 在 HDF5 文件中为每条轨迹建立独立的组，分别存放观测、动作和奖励 | 在同一轨迹组内，按时间步索引读取对应字段 |
| [Cosmos-Predict2.5 的 Bridge 数据](https://github.com/nvidia-cosmos/cosmos-predict2.5/blob/main/docs/post-training_video2world_action.md) | MP4 保存视频，JSON 保存机械臂末端位姿、夹爪状态和控制动作 | 每段视频对应一份逐帧标注，训练时用动作作为视频预测条件 |

#### 2.2.3 开源框架的统一读取与模型适配

百度智能云百舸的 [LoongForge-Embodied](https://github.com/baidu-baige/LoongForge/blob/master/README_zh.md#embodied) 通过统一接口加载 LeRobot v2.0、v2.1、v3.0 和 HDF5 数据。不同来源的轨迹读入后，都按视觉观测、机器人状态、动作、任务和时间戳组织。

![LoongForge 从多种数据源读取统一样本，再按模型进行数据变换、预处理、组批和采样](https://arxiv.org/html/2611.25460v1/figures/data-architecture.png)

*图 12a　[LoongForge-Embodied 技术报告，图 2（v1，第 13 页）](https://arxiv.org/html/2611.25460v1#S5.F2)　数据格式适配与模型专用处理*

**统一读取后，各模型仍需独立配置采样、数据变换和组批方式。** 在 LoongForge 中，Fast-WAM 只需指定多帧观测的采样时刻，即可沿用默认的样本索引。Wall-OSS 则通过调整数据集长度和索引映射划分训练集与测试集。

**其他开源框架的数据处理方式**

- [openpi](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/training/data_loader.py#L125-L191) 在读取后重组字段、归一化状态和动作，再转换为模型输入。
- [OpenWAM](https://github.com/OpenWAM-Official/OpenWAM/blob/74457862cd39f4f0147e99eced627931a5617ed1/openwam/dataloader/libero.py) 自行实现 [LeRobot v3 读取器](https://github.com/OpenWAM-Official/OpenWAM/blob/74457862cd39f4f0147e99eced627931a5617ed1/openwam/dataloader/bases/lerobot_v3_reader.py)，针对 LIBERO 组织多路相机画面。
- [Isaac-GR00T 的参考实现](https://github.com/NVIDIA/Isaac-GR00T/blob/83485ee431d67abd90f3d7032e917df368bef05f/README.md#L312-L348) 则提供 LeRobot v3 转 v2 工具，并用 `meta/modality.json` 描述各模态字段。

![三类训练任务的输入与监督目标对照](figures/tasks.svg)

*图 12b　同一轨迹在三类训练任务中的输入与监督目标*

同一条轨迹中的动作，在策略训练中是预测目标，在动作条件视频预测中是已知输入。联合训练则同时预测动作和未来画面。

<a name="行业方案对照"></a>

<a name="通用训练框架与模型专用实现"></a>

### 2.3 开源训练框架与模型套件

| 团队与项目 | 公开实现与定位 | 对具身训练框架的启示 |
| --- | --- | --- |
| 百度百舸 · [LoongForge-Embodied](https://github.com/baidu-baige/LoongForge/blob/master/README_zh.md) | 多种 VLA、WAM 共用 PyTorch 后端，按模型配置分片和冻结特征缓存 | 由模型声明可复用的特征 |
| Hugging Face · [LeRobot](https://github.com/huggingface/lerobot/blob/main/docs/source/lerobot-dataset-v3.mdx) | 机器人学习工具库，按轨迹和字段组织视频、状态与动作 | 共用数据接口，保留各模态独立的采样窗口 |
| 逐际动力 · [FluxVLA](https://github.com/FluxVLA/FluxVLA) | 通过统一配置和模块接口衔接数据、训练与部署 | 将模型适配与训练流程分离，便于替换单个组件 |
| NVIDIA · [Cosmos](https://github.com/nvidia-cosmos/cosmos-predict2.5/blob/main/docs/post-training_video2world_action.md)、[Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) | 分别提供动作条件视频后训练与动作模型训练实现 | 以各自官方实现校验输入、损失与参数更新 |
| 阿里通义 · [Qwen-Robot Suite](https://qwen.ai/blog?id=qwen-robotsuite) | 模型套件，公开资料介绍跨机器人操作数据对齐与世界建模 | 参考多机器人数据表示，未核实完整开源训练框架 |

<a name="数据处理与一致性检查"></a>

## 3 具身训练框架总体设计

![具身训练框架总体架构，覆盖模型任务、模型适配、四类并行策略、HyperParallel 通用能力与 RSI 自动优化](figures/embodied-training-architecture.svg)

*图 13　具身训练框架总体架构（设计方案） · [查看原图](figures/embodied-training-architecture.svg)*

### 3.1 四套具身配方的并行现状

本分支的[四套 LIBERO 配方](reference/STATUS.md)默认单卡运行。配置多卡训练后采用 **FSDP2**，各卡处理不同样本，分摊参数、梯度和优化器状态。四套配方均设置 `root_only: true`，在根模块统一收集参数。

| 模型 | 多卡时的分片范围 | 同一卡上完成的计算 |
| --- | --- | --- |
| [GR00T N1.7](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/groot_n17/recipes/libero_spatial.yaml#L1-L26) | 视觉语言主干和动作头共用根模块分片边界 | 动作头读取本卡主干输出并预测动作 |
| [π0.5](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/pi05/recipes/libero_spatial.yaml#L1-L20) | 动作专家及相关投影参与分片，冻结的主干在各卡保留副本 | 主干与动作专家执行联合注意力 |
| [Fast-WAM](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/fastwam/recipes/libero_spatial.yaml#L1-L36) | 视频专家、动作专家及本体状态投影参与分片，冻结的 VAE 保留副本 | 视频与动作分支联合去噪 |
| [OpenWAM-α](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/openwam_alpha/recipes/libero.yaml#L1-L39) | 按上游配置排除冻结参数，其余参数统一分片 | 视频与动作分支联合前向，分别计算损失 |

[通用 HyperAutoModel](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/_transformers/model_builder.py#L252-L295) 支持先规划张量并行（TP）、上下文并行（CP）和专家并行（EP），再[应用 FSDP2](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/_transformers/model_builder.py#L727-L747)。四套配方采用的[具身模型构建路径](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/embodied.py#L295-L331)要求数据并行度和分片度都等于进程总数。**增加卡数能分摊模型状态，每张卡仍需处理本地样本的完整视频窗口，并执行所有分支。**

<a name="视频帧与动作序列的时序校验"></a>
<a name="重叠窗口的数据复用"></a>
<a name="轨迹窗口负载均衡"></a>

### 3.2 从长序列负载均衡到具身轨迹调度

**同样多的 token，计算量可能不同。** 一张卡处理一条 8,192 token 的序列，另一张卡处理两条独立的 4,096 token 序列。标准稠密因果注意力的计算量近似随序列长度的平方增长，前者的注意力计算量约为后者的两倍。

**同样多的视频帧，读取成本也可能不同。** [OpenWAM-α 的 LIBERO 配方](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/openwam_alpha/recipes/libero.yaml#L66-L97)在 32 个动作步内，每路相机每隔 4 步取一帧，共取 9 帧。两个窗口若只错开 4 步，就有 8 帧重叠。分给不同进程可能重复解码，集中到同一进程又可能拖慢一张卡。[现有配方](reference/OPENWAM_CASE.md)采用固定组批，尚未接入基于计算成本的调度。

| HyperParallel 已有能力 | 具身训练的能力缺口 |
| --- | --- |
| **成本估计**　[默认模型](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/distributed_data/cost_model.py#L249-L275)根据元数据估算主干线性层和注意力开销，可[替换成本函数](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/distributed_data/cost_model.py#L278-L290)。 | 补入视频解码、ViT 和 VAE 开销，区分可与训练重叠的预处理和实际取数等待。 |
| **跨卡组批**　[贪心算法](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/distributed_data/balancing_algorithm.py#L221-L292)优先分配高成本样本。每卡一个 Pack 且只受 token 容量约束时，可在[两个 Pack 之间重新分配样本](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/distributed_data/balancing_algorithm.py#L434-L480)。 | 保持同一窗口内的图像、状态与动作同步，按分辨率和帧数等可合批条件分桶。 |
| **数据读取**　可索引数据集（Map-style）提供离线元数据后，[目标卡按分配结果直接读取](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/distributed_data/native_source.py#L344-L365)，无需跨卡搬运样本。 | 按轨迹、相机和源帧索引复用解码结果，保留各窗口独立的随机增强。 |
| **异步预取**　[独立数据进程](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/distributed_data/process_data.py#L182-L242)通过双缓冲提前分配并读取下一批样本，[独立复制流](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/distributed_data/device_prefetch.py#L178-L218)负责异步传输（H2D）。 | 按解码等待时间和可用内存调节预取深度，避免长窗口占满缓存。 |

> **设计思路**　以完整轨迹窗口为调度单位，在元数据中记录相机、源帧索引和各分支的预计耗时。桶内分配样本时，比较集中读取重叠帧与分散计算两种方案，以最慢卡的预计完成时间为选择依据。

<a name="子模型分片与调度"></a>

### 3.3 从模型参数分片到异构子模型协同

**主干和动作头分别分片后，仍可能在同一张卡上执行。** 若进一步把两者放到不同设备组，[Praxis-1 的动作专家](#异构子模型的分片与设备分配)就需要跨卡读取视频主干 8 层的特征。

| HyperParallel 已有能力 | 具身训练的能力缺口 |
| --- | --- |
| **参数收集**　[FSDP2Manager](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/distributed/_builder/fsdp_adapter.py#L801-L845) 支持按根模块或选定子模块分片。GR00T 直接调用内部模型的 `forward`，目前在外层统一收集参数。 | 为主干和动作头分别确定能触发参数收集与释放的调用边界，减少两侧完整参数同时驻留的时间。 |
| **设备分配**　[具身构建入口](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/embodied.py#L295-L331)让主干和动作分支共用同一组设备。 | 支持为主干和动作分支分别指定设备组及分片策略。 |
| **跨层依赖**　[策略封装](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/components/modules/policy.py#L100-L124)保留原生前向，动作头可直接读取本卡主干特征。 | 分组后需按动作分支的使用顺序传输各层特征。动作损失参与主干更新时，还要将多条路径的梯度汇总回对应层。 |

> **设计思路**　先按主干和动作分支各自的显存需求确定分片粒度，再比较共用设备与分组执行的预计步时。分组时，主干逐层发送动作分支所需的特征，让传输与后续层计算重叠。若跨卡等待抵消了并行收益，则保留同组执行。

<a name="视频序列并行"></a>

### 3.4 从通用上下文并行到视频时空切分

**模型参数能放进显存，单条视频的激活仍可能放不下。** 以 Cosmos Bridge 为例，假设保留首帧，其余帧按 4 倍压缩，空间按 8 倍压缩后再按 2 × 2 分块。13 帧、256 × 320 的视频对应 4 × 16 × 20 = **1,280** 个位置。若扩展至 81 帧、720 × 1,280，单路就有 21 × 45 × 80 = **75,600** 个位置。

| HyperParallel 已有能力 | 具身训练的能力缺口 |
| --- | --- |
| **样本分配**　[具身配方](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/embodied.py#L269-L330)按数据并行方式向各卡分发不同样本。 | 同一 CP 组内各卡共享窗口索引，组间分配不同样本。 |
| **位置切分**　[ContextParallel](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/core/context_parallel/context_parallel.py#L425-L455)支持按序列维切分注意力输入，在序列维和注意力头维之间[转换布局](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/core/context_parallel/context_parallel.py#L385-L423)。 | 让视频块、位置编码和噪声使用同一套位置索引，避免切分后错位。 |
| **监督归约**　[监督计数接口](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/components/losses/model_output.py#L100-L125)可按掩码统计有效元素。 | 切分后按原模型分别归约视频和动作损失。若仅监督未来帧，需排除首帧和补齐位，再按原有样本或元素权重汇总。 |

> **设计思路**　将同一轨迹窗口按视角、时间和空间位置划分为视频块，每块保留全局坐标和对应的动作区间。根据每卡可用显存和跨卡通信量，联合选择视频块的切分方式、上下文并行度与 FSDP 分片度。

<a name="混合注意力调度"></a>

### 3.5 从序列均分到混合注意力负载均衡

**等长的查询块可能需要不同的通信量。** 假设一张卡只负责动作查询。按[第 1.4 节](#混合注意力并行)的掩码，Fast-WAM 首帧模式下可以省去未来视频的键和值（K/V）传输。换成 OpenWAM Mutual 模式，即使动作长度不变，这张卡也要读取远端的未来视频特征。

| HyperParallel 已有能力 | 具身训练的能力缺口 |
| --- | --- |
| **识别分支**　[ContextParallel.apply](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/core/context_parallel/context_parallel.py#L473-L526)通过模块钩子识别查询、键和值（Q、K、V）。 | [OpenWAM](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/openwam_alpha/recipes/libero.yaml#L1-L8)在联合前向中调用各分支投影。并行接口还需获知拼接后的分支边界、全局位置和可见范围。 |
| **计算均衡**　[首尾查询交换](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/core/context_parallel/context_parallel.py#L455-L471)可在 `ulysses_degree=1` 的路径上调整查询分布。 | 区分完全可见、部分可见和完全屏蔽的块，按算子实际执行的工作量估算耗时。 |
| **特征通信**　[完整 K/V 收集](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/core/context_parallel/context_parallel.py#L580-L612)让每张卡都能访问全序列的键和值。 | 按需传输时，仍须对每个查询的全部可见位置统一做 Softmax，反向将梯度累加到源分片。 |

> **设计思路**　由注意力掩码生成每个查询块需要访问的 K/V 块清单，按预计计算耗时分配查询块。每张卡合并本地清单，在同一层内复用多个查询块所需的远端 K/V。若多数查询都需要完整序列，则沿用全量收集。

<a name="任务配置与调优流程"></a>

## 4 具身训练 RSI 与 Benchmark 设计

具身训练 RSI 旨在让智能体组合第三章的四类并行策略，自动优化数据读取和训练执行流程。除衡量训练程序的端到端吞吐提升外，评测还将检验 HyperParallel 能否降低智能体生成高性能训练程序的时间和算力成本。

<a name="41-业内研究智能体的架构与演进"></a>

### 4.1 业内 RSI 架构与技术演进

<a name="autoresearch-单智能体实验闭环"></a>

**Andrej Karpathy · [AutoResearch](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/README.md#L7-L17) 逐轮改进训练脚本**

![AutoResearch 单智能体修改训练代码、评测、记录和回滚的流程](figures/autoresearch-loop.svg)

*图 14　根据官方仓库 [program.md](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/program.md#L92-L110)、[train.py](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/train.py#L603-L622) 和 [prepare.py](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/prepare.py#L31) 绘制（228791f） · [查看大图](figures/autoresearch-loop.svg)*

研究者固定实验规则，智能体只改 `train.py`。每轮训练 5 分钟，按验证集每字节比特数（`val_bpb`）决定保留或回滚。[示例记录](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/program.md#L83-L104)同时保留了成功和失败的尝试。

**Google DeepMind · AlphaEvolve 从多个程序版本中搜索**

![AlphaEvolve 从程序库抽样，由模型生成修改，评估后写回程序库](figures/alphaevolve-fig2.png)

*图 15　[Google DeepMind，AlphaEvolve，图 2（v1，第 4 页）](https://arxiv.org/pdf/2506.13131v1#page=4)，仅裁去页眉与原图注*

AlphaEvolve 从程序库抽取已有实现，交给语言模型生成修改。评估器为新程序打分并写回程序库，后续搜索可以从不同版本继续。

**Weco AI · AIDE² 同时优化任务程序和研究智能体**

![AIDE² 左侧为研究智能体版本树，中间为多任务优化，右侧为具体任务代码](figures/aide2-fig1.png)

*图 16　[Weco AI，AIDE²，图 1（v1，第 2 页）](https://arxiv.org/pdf/2609.26457v1#page=2)，仅裁去页眉与原图注*

内层用公开分数筛选任务代码，外层用留出任务的独立评分筛选智能体。入选的智能体可以继续修改自身代码，改变下一代解决问题的方法。

| 其他代表系统 | 更新对象 | 更新依据 |
| --- | --- | --- |
| [阿里通义 · AgentEvolver，图 2](https://arxiv.org/html/2511.10395v1) | 决策策略 | 自动生成任务，将结果归因到具体决策并训练策略 |
| [Microsoft Research · SkillOpt，图 1、2](https://www.microsoft.com/en-us/research/blog/skillopt-agent-skills-as-trainable-parameters/) | 技能文本 | 冻结执行模型，按运行记录修订技能，验证得分提高后采纳 |
| [Meta FAIR 等 · DGM-Hyperagents，图 1](https://arxiv.org/html/2603.19461v1) | 解题与改进程序 | 元智能体既能改任务智能体，也能改自身的更新方法 |

### 4.2 HyperInfraRSI 现有能力与具身训练扩展

![HyperInfraRSI 上层依次进行性能分析、规划、试验与验收，下层审查并复用试验记录](figures/hyperinfrarsi-fig1.png)

*图 17　[HyperInfraRSI，图 1（v1，第 2 页）](https://arxiv.org/pdf/2612.05885v1#page=2)，仅裁去页眉与原图注*

**单任务优化**　以图 17 的因果掩码为例，智能体提议用隐式掩码省去显式构造。组件控制器核对输出和梯度，训练控制器确认新路径生效，再关闭性能采集，测量完整训练步耗时。

**跨任务复用**　系统记录每次试验及验收结果，经审查、去重后，将可复用的操作步骤、检查规则和测试写入版本库。

[论文表 1](https://arxiv.org/html/2612.05885v1)中，Qwen2.5-VL-3B 已配置预取，训练入口却绕过了预取器。接通预取器后，取数等待中位数从 313 毫秒降至不足 1 毫秒。关闭性能采集后，监督 token 吞吐提高 **8.04%**。

按[现有调优流程](https://github.com/mindspore-ai/hyper-infrarsi/blob/057828e2e5abec6e42b70ea00c04fbdf964933f6/docs/tutorials/workflow.md#L11-L28)，智能体提交候选，任务方独立验收。下表对照 HyperInfraRSI [057828e2](https://github.com/mindspore-ai/hyper-infrarsi/tree/057828e2e5abec6e42b70ea00c04fbdf964933f6) 的实现，源码链接需仓库访问权限。

| HyperInfraRSI 可复用能力 | 具身训练需要扩展的能力 |
| --- | --- |
| **定义任务**　[Task](https://github.com/mindspore-ai/hyper-infrarsi/blob/057828e2e5abec6e42b70ea00c04fbdf964933f6/infrarsi/harness/baseline.py#L47-L66) 固定程序、设备、批量、token 数、计时窗口和容差。 | 绑定相机、源帧、动作区间、掩码和噪声。分别统计样本、有效动作和视频预测位置。 |
| **定位瓶颈**　[性能分析工具](https://github.com/mindspore-ai/hyper-infrarsi/blob/057828e2e5abec6e42b70ea00c04fbdf964933f6/profiler/profile_tool.py)分析设备空闲、算子和通信重叠。 | 在同一步追踪解码、视频编码、动作计算和跨层传输，定位最慢卡的等待原因。 |
| **构造候选**　[compile_pipeline](https://github.com/mindspore-ai/hyper-infrarsi/blob/057828e2e5abec6e42b70ea00c04fbdf964933f6/infrarsi/compiler/api.py#L387-L405) 支持[并行布局、激活管理与通信调度](https://github.com/mindspore-ai/hyper-infrarsi/blob/057828e2e5abec6e42b70ea00c04fbdf964933f6/ARCHITECTURE.md#L34-L56)。 | 接入联合前向、冻结范围和损失归约，描述时空位置与跨分支掩码。 |
| **快速试跑**　[离线仿真](https://github.com/mindspore-ai/hyper-infrarsi/blob/057828e2e5abec6e42b70ea00c04fbdf964933f6/ARCHITECTURE.md#L58-L69)筛选布局，[Trials.trial](https://github.com/mindspore-ai/hyper-infrarsi/blob/057828e2e5abec6e42b70ea00c04fbdf964933f6/preflight/hot_reload/managed.py#L468-L473) 在常驻作业中试跑兼容候选。 | 保留真实读取路径，分开测冷、热缓存，防止沿用上轮已解码数据。 |
| **独立验收**　[evaluate](https://github.com/mindspore-ai/hyper-infrarsi/blob/057828e2e5abec6e42b70ea00c04fbdf964933f6/infrarsi/harness/acceptance.py#L126-L190) 配对计时，[数值对照工具](https://github.com/mindspore-ai/hyper-infrarsi/blob/057828e2e5abec6e42b70ea00c04fbdf964933f6/infrarsi/trainer/parity.py#L437-L459)核对梯度、权重和优化器状态。 | 识别漏读相机、跳过分支和错算损失权重，检查收敛与任务效果。 |
| **经验复用**　可查阅[历史记录](https://github.com/mindspore-ai/hyper-infrarsi/blob/057828e2e5abec6e42b70ea00c04fbdf964933f6/docs/tutorials/workflow.md#L26-L32)。HyperParallel 的[历史控制器快照](https://github.com/mindspore-ai/hyper-parallel/tree/654449c7e/.agent/skills/mfu-riser)也保留试验档案。 | 分别记录经验、规则和规则生成程序的版本，在新任务上区分各自收益。 |

<a name="具身评测题"></a>

### 4.3 面向具身训练的 RSI Benchmark 设计

[首轮评测](reference/rsi-tasks/README.md)拟从 [GR00T N1.7 在 LIBERO Spatial 上的微调](reference/rsi-tasks/GR00T-DRAFT.md)开始。目前仍在建立训练基线。待独立训练对照、收敛和 LIBERO 闭环验收通过，且评测程序完成标定后，再冻结基线并启动正式评测。

#### 代表模型与优化方向

| 训练任务 | 代表模型 | 主要优化方向 |
| --- | --- | --- |
| 根据观测和指令预测动作 | GR00T N1.7、π0.5 | 多视角数据预取、主干与动作专家协同计算 |
| 联合预测未来视频和动作 | OpenWAM-α、Fast-WAM | 重叠帧复用、视频与动作分支调度、混合注意力并行 |
| 根据已知动作预测视频 | Cosmos-Predict2.5 | 视频时空切分、激活重计算、通信与计算重叠 |

<a name="动作条件视频预测"></a>
<a name="视频序列长度的计算口径"></a>

**Cosmos 的动作条件视频预测示例**

[Bridge 示例](https://github.com/nvidia-cosmos/cosmos-predict2.5/blob/main/docs/post-training_video2world_action.md)将 13 帧 256 × 320 画面与 12 步七维动作配对。[第 3.4 节](#视频序列并行)估算的 81 帧长窗口需单独建题，序列长度以实际分块结果为准。

![视频帧、动作和噪声构成一次训练更新](figures/video-step.svg)

*图 18　动作条件视频预测的训练过程示意*

<a name="多智能体优化与独立评测"></a>

#### 智能体的优化范围

| 阶段 | 评测方式 | 智能体的起点与权限 |
| --- | --- | --- |
| 首轮 | 框架内优化 | 从冻结配方的副本出发，保留 HyperParallel 训练循环和 FSDP2 分片路径，优化取数、算子、并行配置与通信调度 |
| 首轮 | 开放重构 | 从同一配方的副本出发，可重写模型构建和训练循环，也可替换整个框架 |
| 后续 | 从规格生成 | 仅提供任务规格、模型资产和接口约定，由智能体选择技术栈并生成训练程序 |

三种方式均允许等价的自定义算子。首轮两组的差异反映放宽修改权限的收益。开放组仍可使用 HyperParallel，评测时记录实际执行的组件。

#### 训练加速与质量要求

同一任务的三种评测共用独立评测程序和冻结基线。硬件、模型、初始权重、数据顺序和训练量保持一致。智能体在开发集上调优，评测端只对最终提名版本做隐藏验收。

![任务定义、智能体、集群和独立评测](figures/system.svg)

*图 19　拟议的具身调优流程。单智能体和多智能体共用评测端。*

<a name="独立复测与对照实验"></a>
<a name="评测条件与质量门槛"></a>

计时从真实取数开始，到参数更新完成。只有训练输入、梯度、参数更新、收敛和任务效果通过[质量检查](reference/ACCEPTANCE.md)的方案才能计分。

**端到端加速比 = 冻结基线耗时 ÷ 候选程序耗时**

例如，OpenWAM-α 可复用相邻窗口的重叠帧。若少读一路相机或漏算视频损失，即使训练更快也不计分。策略模型还需检查 LIBERO 任务成功率，视频模型需检查预测误差和动作条件是否生效。

**独立验收与性能复测**

![只读评测环境、候选验收和独立复测](figures/grading.svg)

*图 20　候选通过质量检查后，在独立环境中复测性能*

GR00T 的[现有冒烟脚本](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/scripts/smoke_groot_n17.py)和[单步配方](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/groot_n17/recipes/libero_spatial.yaml)尚不足以建立正式基线。完整训练、收敛和闭环效果按[具身训练验收协议](reference/ACCEPTANCE.md)检查，计时规则与 [HyperInfraRSI 上游实现](https://github.com/mindspore-ai/hyper-infrarsi/blob/057828e2e5abec6e42b70ea00c04fbdf964933f6/infrarsi/harness/measurement.py#L114-L125)有所不同。

<a name="训练校验与自动优化对照实验"></a>

#### 智能体优化效率与自改进能力

**首次达标卡时**指从任务开始到开发集首次达到性能目标所消耗的累计卡时。**最终达标率**是通过独立验收且达到加速目标的运行次数占全部预定运行次数的比例。失败和超时均计入分母及总成本。

| 评测维度 | [对照方法](reference/RESEARCH_QUESTIONS.md) | 主要指标 |
| --- | --- | --- |
| 自动优化 | 固定任务、加速目标和预算，按评测方式分别统计 | 最终达标率、首次达标卡时、总卡时 |
| 框架贡献 | 从相同规格出发，[只改变是否提供 HyperParallel](reference/RESEARCH_QUESTIONS.md#rq6-对照组) | 达标率和卡时差异、智能体消耗的 token 数 |
| 经验迁移 | 固定流程和领域知识，在新模型上比较有无历史经验的表现 | 最终达标率与首次达标卡时的变化 |
| 递归自改进 | 对比固定规则和逐代改写规则的智能体，在未参与规则筛选的新任务上评测 | 各代最终达标率和总卡时，含规则更新成本 |

Fast-WAM 和 π0.5 留作经验迁移评测，待优化流程和经验库固定后再启用。

<a name="训练框架与调优系统的联调接口"></a>

#### 训练框架与 RSI 的联调安排

![具身训练框架与 RSI 共用任务定义、启动接口与评测记录](figures/tracks.svg)

*图 21　训练框架与 RSI 的并行开发及联调节点*

[当前工作](reference/STATUS.md)集中在建立 GR00T 训练基线、检查评测程序和核对 OpenWAM-α 的轨迹窗口，尚无正式加速成绩或递归改进结论。
