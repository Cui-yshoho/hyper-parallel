# VLA 和 WAM 的模型机制、训练难点与研究现状

**阶段性技术报告 · 2026-12-01**

VLA（Vision-Language-Action）根据视觉、语言与机器人状态生成可执行动作。WAM（World-Action Model）将未来视觉建模引入动作学习。从常见生成式 VLM 和视频 DiT 出发，可以沿三条线理解具身模型的技术难点。首先，动作监督有自己的归约单位。其次，未来视频和动作必须对应同一段真实交互。最后，训练时可见的信息要与部署时的推理方式相匹配。本文用 π0.5、GR00T N1.7、FastWAM 和 OpenWAM-α 说明这些问题。[π0.5 论文](https://arxiv.org/abs/2504.16054) · [FastWAM 论文](https://arxiv.org/abs/2603.16666) · [OpenWAM-α 论文](https://arxiv.org/abs/2609.07398)

## VLM、视频 DiT、VLA 和 WAM 的关系

| 模型路径 | 条件输入 | 训练目标 | 推理产物 |
| --- | --- | --- | --- |
| 常见生成式 VLM | 图像和文本 | 预测下一个文本 token | 文本序列 |
| π0.5、GR00T 的连续动作路径 | 当前视觉、指令和机器人状态 | 学习连续动作块的速度场 | 可执行动作块 |
| 以 Wan 为例的视频 DiT | 文本、首帧或其他视觉条件 | 预测视频 latent 的去噪目标或速度 | 生成视频 |
| FastWAM、OpenWAM-α | 当前视觉、指令和配方所需的机器人状态 | 学习未来视频 latent 与动作 | 动作块，部分推理路径还生成未来视频 |

DiT 描述的是去噪网络的实现方式。GR00T N1.7 就是一个 VLA，其视觉语言骨干为 DiT 动作头提供条件。π0.5 也包含动作专家，论文同时使用语言、离散动作和连续动作等监督。下文以这两种 VLA 的连续动作路径为例。WAM 则把未来视觉引入训练目标，未来视频在推理时承担的角色由模型的信息流决定。[GR00T N1.7 官方实现](https://github.com/NVIDIA/Isaac-GR00T) · [π0.5 论文](https://arxiv.org/html/2504.16054v1) · [FastWAM 论文](https://arxiv.org/html/2603.16666v2) · [OpenWAM-α 论文](https://arxiv.org/abs/2609.07398)

## 从 VLM 到 VLA

### 条件编码与动作生成

动作块通常表示为 `[B, H, D]`，其中 `H` 是预测的控制步数，`D` 是每步动作维度。以常见的 flow matching 写法为例，训练从示范动作 `a` 和高斯噪声 `ε` 构造中间状态 `aₜ = (1−t)a + tε`，然后在观测和指令的条件下预测速度 `ε−a`。推理从噪声开始沿学习到的速度场积分，生成整段动作。实现中应沿用上游定义的时间方向、训练目标和采样器。π0.5 还会将机器人本体状态离散化，放入多模态前缀。相机键名、状态量化和动作归一化因此都属于模型输入约定。[π0.5 论文](https://arxiv.org/html/2504.16054v1)

### 动作损失与梯度累积

文本训练通常按有效标签 token 归约。具身动作训练需要先确认上游在哪一级取均值。GR00T 按有效动作坐标归一化。在两卡有效坐标分别为 10 和 30、两卡本地均值为 1 和 3 的示例里，正确的全局均值为 `(10 × 1 + 30 × 3) / 40 = 2.5`。直接平均两个 rank 的均值会得到 2.0。π0.5 的 LIBERO 微调示例按整个动作窗口取均值，包含 episode 尾部为补足窗口而重复的动作。FastWAM 又有另一种约定，先按每个样本内部的有效动作步求均值，再做样本聚合。跨 rank 和 micro-batch 的归约必须与原生目标匹配。[GR00T 对齐记录](groot-n17-recipe.md#双卡-fsdp) · [π0.5 微调说明](hyper-embodied-training-plan.md#五π05-微调和导出) · [FastWAM 训练实现](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/src/fastwam/models/wan22/fastwam.py#L522)

GR00T 的一次接入对照还发现，单卡单 micro-batch 时，把上游已归一化的 loss 先放大、再在梯度上除回去，会改变 BF16 舍入路径。校验一次更新时，应固定真实样本、RNG 与优化器参数组，并同时比较 loss、梯度范数和参数更新。[GR00T 单卡基线与 Trainer 接入](groot-n17-recipe.md#hyper-trainer-单卡入口)

## 从视频 DiT 到 WAM

### 轨迹采样与 latent 时间轴

一条 WAM 样本的当前观测、未来视频和未来动作来自同一 episode、同一锚点。控制步和相机帧可以使用不同的采样间隔，视频还要经过 VAE 的时间压缩。以一份 OpenWAM 的 LIBERO 微调配方为例，动作取 32 步，视频按源帧偏移 `0, 4, …, 32` 读取 9 帧，偏移 0 对应当前观测。进入视频 loss 前，padding mask 还要映射到 latent 时间轴，并按实现处理用于条件化的首帧。按帧对齐看似只影响数据准备，实际会改变模型看到的条件与被监督的目标。[OpenWAM 训练配方](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/openwam_alpha/recipes/libero.yaml) · [轨迹窗口实现](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/data/embodied/trajectory.py)

### 视频与动作的联合去噪

WAM 训练通常把视频和动作分别作为去噪目标，并按权重合成 loss。实现时应逐路核对时间步采样、噪声调度、首帧是否计入视频 loss，以及无效时间步和动作槽位如何屏蔽。FastWAM 的训练实现分别采样两路时间步，先计算各路的有效位置损失和时间步权重，再合成总目标。OpenWAM-α 的联合训练也分别计算视频与动作损失，再合成目标。两路 loss 的数量级和分母各自有含义，适配前后要分别比较。[FastWAM 训练实现](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/src/fastwam/models/wan22/fastwam.py#L522) · [OpenWAM-α 论文](https://arxiv.org/abs/2609.07398)

### 注意力信息流与推理成本

FastWAM 中，未来视频 tokens 与动作 tokens 共享当前观测首帧的视觉条件。在联合自注意力里，动作 tokens 只读取首帧和动作分支，未来视频参与训练监督。推理时保留首帧的视觉特征，随后生成动作块，省去了未来视频去噪。OpenWAM-α 的代表性联合去噪配置通过双向的视频与动作注意力耦合两路生成，动作可以利用视频分支的状态。两者的工程区别由注意力信息流和推理程序共同决定。替换注意力算子或裁剪推理分支时，应检查 **query 到 key 的可见关系**，并核对部署时仍然可得的条件。[FastWAM 论文图 2](https://arxiv.org/html/2603.16666v2) · [OpenWAM-α 论文](https://arxiv.org/abs/2609.07398) · [OpenWAM-α 官方实现](https://github.com/OpenWAM-Official/OpenWAM)

## 策略导出与闭环控制

闭环执行遵循「读取观测 → 生成动作块 → 反归一化与坐标转换 → 执行前几步 → 重新观测」。这里要区分**预测窗口、每次重规划之间执行的步数、去噪迭代次数**。FastWAM 的评测配方每次执行动作块前 10 步。对齐推理时，固定初始状态与采样 seed，先核对 processor 输出，然后比较反归一化后的动作和实际交给环境的控制量。夹爪符号、相对或绝对坐标以及控制频率都可能影响闭环结果。导出产物因此要同时带上策略所需的处理配置和统计。[LIBERO 评测流程](hyper-embodied-training-plan.md#四共用-libero-闭环评测) · [FastWAM 评测配方](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/fastwam/recipes/libero_eval.yaml) · [动作转换实现](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/evaluation/video_action.py)

## 工程难点与验收方法

具身适配中有一类问题很难靠冒烟测试发现。输入 shape 正常、前反向能跑、loss 有限，错误的轨迹对齐、归约或动作约定仍可能改变优化更新和控制行为。可以用下面的顺序建立对照，每一阶段都固定与它相关的上游条件。

| 验证阶段 | 要检查的问题 |
| --- | --- |
| 样本与 processor | 固定一个 episode 的首帧和末帧，对照相机顺序、状态和动作时间索引、归一化结果及 padding mask。样本索引相同还要核对处理后的值。 |
| 前反向与参数更新 | 固定样本和随机状态，逐路比较 loss、梯度和一次参数更新。多卡用不等有效样本数或动作数覆盖归约边界。 |
| 冻结、分片与恢复 | 检查哪些参数参与梯度，按实际前向访问路径确定分片位置。联合注意力或直接调用内部 `forward` 时，模块树只能提供参考。恢复后核对样本顺序、随机状态和优化器更新。 |
| 平台算子与性能 | 把算子等价性与整模型性能分别验证。例如 FastWAM 接入昇腾时，分别对照 VAE 编码输出和三轴 RoPE 频率表，再验证缩小模型的前反向。完整模型的峰值显存、编码器迁移开销和吞吐需要实测。 |
| 导出与闭环 | 先用部署接口严格重载，再比较同一观测下的归一化输入和实际控制量。闭环报告同时记录任务、初始状态、执行步长和推理延迟。 |

例如，GR00T 通过不等有效动作数和梯度累积的双卡对照检查训练归约。FastWAM 在昇腾上先验证其 CUDA 图编码路径可由上游 eager VAE 编码承接，再分别核对官方 VAE 和缩小模型的结果。这种由输入、算子到参数更新的检查顺序，也适用于其他模型和训练框架。[GR00T 对齐记录](groot-n17-recipe.md#双卡-fsdp) · [FastWAM 昇腾验证](hyper-embodied-training-plan.md#fastwam-eager-vae-训练入口)

## 技术与研究现状

### 未来预测、泛化与实时控制

- **推理时需要保留多少未来信息。** FastWAM 的受控对比表明，在其所测任务中，保留训练时的视频监督、去掉推理时的未来视频生成，仍能获得有竞争力的控制表现。Faster-WAM 则报告，在其 LIBERO-Plus 对比中，高效保留未来特征比 FastWAM 的直接动作路径更能应对分布变化。这两项工作提示应在同一评测协议下，联合观察成功率、受扰动表现和推理延迟，再判断未来预测在具体任务上的价值。[FastWAM](https://arxiv.org/abs/2603.16666) · [Faster-WAM](https://arxiv.org/abs/2608.04404)
- **预训练数据能迁移什么能力。** π0.5 探索机器人数据和语义监督的联合训练。OpenWAM-α 研究视频生成先验、视觉表示、视频与动作交互和具身预训练，并在其受控实验中观察到预训练主要改善分布外泛化。工程上的开放问题是怎样选取不同来源的数据，同时保留各机器人形态的状态、动作和相机约定。[π0.5](https://arxiv.org/abs/2504.16054) · [OpenWAM-α](https://arxiv.org/abs/2609.07398)
- **闭环评测需要覆盖扰动和时延。** LIBERO-Plus 用相机视角、机器人初始状态等可控扰动评估鲁棒性。真实控制还要考虑推理耗时期间环境和机器人状态的变化。Physical Intelligence 的 RTC 让模型在执行上一动作块时生成下一块，并利用重叠部分约束动作衔接。对于具身适配，任务成功率之外，动作块的端到端延迟、重规划周期和动作衔接质量也是独立的验收维度。[LIBERO-Plus](https://arxiv.org/abs/2510.13626) · [Real-Time Action Chunking](https://www.pi.website/research/real_time_chunking)

### 训练框架承担的职责

数据迭代、梯度累积、并行执行、优化器和训练状态恢复可以跨模型复用。轨迹处理、动作表示、原生损失和策略输出转换由模型及任务决定。比较框架时，可以沿着一个训练样本从读取到参数更新的路径，追踪谁准备模型输入、谁定义训练目标、谁管理分布式状态。

**VLA 可以复用 VLM 的观测处理和训练基础设施。** VeOmni 的 Qwen3-VL 示例展示了多模态模型如何配置算子和并行计划。具身任务还需要从 episode 读取动作窗口，为动作专家准备输入，并按动作监督语义归约 loss。VeOmni 列出的社区案例 LingBot-VLA 在自己的工程中提供 VLA 数据集、collator 和训练入口，配置会明确相机、动作维度、归一化和 flow matching 目标。HyperParallel 的 π0.5 示例则用配方把这些差异接到现有 VLM Trainer 上。两个案例体现了同一条边界，视觉语言骨干可以共享训练基础设施，动作监督需要由策略明确表达。[VeOmni Qwen3-VL 接入示例](https://veomni.readthedocs.io/en/stable/usage/support_new_models/qwen3_vl_example.html) · [LingBot-VLA 训练配置](https://github.com/Robbyant/lingbot-vla/blob/main/configs/vla/Training_Config.md) · [HyperParallel π0.5 配方](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/pi05/recipes/libero_spatial.yaml)

**WAM 可以沿用视频 DiT 的条件编码边界。** VeOmni 的 Wan 接入示例将冻结的条件模型与参加分布式训练的 DiT 分开。MiniMax H3 配方进一步演示，先把视频、音频和文本编码写成离线数据，再读取这些结果进行在线加噪和 DiT 更新。把这个思路用于 WAM 时，一个可验证的做法是缓存冻结编码器的输出，同时保留轨迹锚点、动作窗口和 mask 的对应关系，并在训练时按原生规则采样噪声和时间步。缓存是否划算取决于在线编码成本、缓存读带宽和数据增强方式。这是从视频 DiT 配方推导的 WAM 设计选择，仍需用实际模型验证。[VeOmni DiT 接入指南](https://veomni.readthedocs.io/en/stable/usage/support_new_models/dit_model_guide.html#architecture-overview) · [MiniMax H3 离线编码与训练](https://github.com/ByteDance-Seed/VeOmni/blob/main/docs/examples/minimax_h3.md)

**训练框架、并行后端和策略工具链可以组合使用。** VeOmni 文档提供了在昇腾 Text 和 VLM Trainer 中选用 HyperParallel 作为加速后端的配置。具身工具链方面，LeRobot 提供 π0.5 策略的微调和评测，NeMo AutoModel 为 Praxis-1 提供含 FSDP2、专家并行的全量微调及 LoRA 配方。评估一套接入方案时，分别核对目标模型的训练配方、已验证的并行拓扑，以及导出后可用的策略运行环境。[VeOmni 的 HyperParallel 后端](https://veomni.readthedocs.io/en/stable/key_features/hyper_parallel.html) · [LeRobot π0.5 文档](https://huggingface.co/docs/lerobot/pi05) · [NeMo AutoModel WAM 文档](https://docs.nvidia.com/nemo/automodel/model-coverage/wam/overview)

### 与 VeOmni 社区的合作方向

**首个联合交付可以是一条 VeOmni π0.5 + LIBERO Spatial 微调配方。** VeOmni 已合入可选的昇腾 HyperParallel 后端，Text 和 VLM Trainer 可以通过配置切换 Torch FSDP2 和 Hyper FSDP2，并沿用同一套梯度裁剪和 DCP 流程。HyperParallel 已有 π0.5 双卡训练、断点恢复、LeRobot 策略导出和单回合 LIBERO 验证记录。建议由 VeOmni 社区维护现有 VLM Trainer 中的配方和训练接口，由 HyperParallel 侧提供可复用的 LeRobot 数据与 processor 配置、数值对照脚本，以及昇腾上的双后端验收结果。两边沿用上游 π0.5 模型和 LeRobot 策略格式。 [VeOmni 后端接入 PR](https://github.com/ByteDance-Seed/VeOmni/pull/1466) · [π0.5 验证记录](hyper-embodied-training-plan.md#双卡断点恢复对照)

首轮对照固定 LIBERO Spatial 样本、初始权重、AdamW、动作噪声和时间步，在同一个 VeOmni Trainer 中切换 FSDP 后端。先核对处理后的动作窗口、loss 和动作专家参数更新，再分别对照连续训练四步与第二步保存后恢复到第四步的结果。导出后用 LeRobot 重载并执行一回合 LIBERO，确认训练产物能够用于闭环控制。社区可以用相同的样本和检查项补充 CUDA 结果。策略效果用固定任务集和多个 seed 另行测量。

**动作专家的 FSDP 包装粒度可以作为联合实验。** 当前 π0.5 双卡方案在根模块分片动作专家和投影层，冻结的视觉语言骨干在各卡保留副本。第一组实验保持 DP mesh 相同，仅将动作专家设为独立 FSDP 单元，比较 all-gather 时机、峰值显存和每步耗时。π0.5 的联合注意力会访问动作专家参数，因此要验证访问前已完成参数聚合。若更大规模的 profile 显示动作专家的参数聚合仍是瓶颈，再对照更小的分片组与复制组，衡量通信与显存开销。LingBot-VLA 论文讨论了动作专家专用分片组，其公开逐层包装路径与骨干传入相同的 `fsdp_kwargs`，可作为独立包装的参考。 [π0.5 双卡分片配置](hyper-embodied-training-plan.md#五π05-微调和导出) · [LingBot-VLA 论文 §4.2](https://arxiv.org/html/2601.18692v1) · [LingBot-VLA 逐层包装实现](https://github.com/Robbyant/lingbot-vla/blob/main/lingbotvla/distributed/torch_parallelize.py#L300-L320)

**FastWAM 可以检验 SeedOmni 对视频与动作联合训练的支持。** VeOmni 的 Cosmos3-Nano 配方已支持文本到视频 SFT 和 VAE 离线缓存，训练图跳过动作分支。FastWAM 已有与原生 reader 对齐的视频帧、动作窗口、状态和 padding mask 样本。可以用这些样本验证在线编码与离线缓存是否对应同一轨迹窗口，以及 SeedOmni 的训练图能否同时表达原生视频和动作目标。 [SeedOmni Cosmos3-Nano 配方](https://veomni.readthedocs.io/en/latest/seed_omni/models/cosmos3.html) · [FastWAM 样本对齐记录](hyper-embodied-training-plan.md#fastwam-eager-vae-训练入口)

## 阶段性案例与证据边界

| 模型 | 对照证据及适用范围 |
| --- | --- |
| GR00T N1.7 | 完成双卡单步对照、断点恢复与严格重载。导出策略完成一回合 LIBERO Spatial 任务 0，结果为 0/1。[验证记录](groot-n17-recipe.md#当前进展) |
| π0.5 | 双卡连续训练与第 2 步恢复后的第 3、4 步动作头分片逐位一致。此前的单步导出策略在 LIBERO Spatial 任务 0 的一回合试跑中于第 154 步成功。[验证记录](hyper-embodied-training-plan.md#双卡断点恢复对照) |
| OpenWAM-α | 缩小架构对照覆盖三组视频与动作 loss 权重、参数更新及优化器状态重载。[验证记录](hyper-embodied-training-plan.md#三接入现有训练流程) |
| FastWAM | 在昇腾上用缩小版 VAE、单层 MoT 和合成文本 embedding 完成 BF16 前反向与一次更新，另用官方 Wan2.2 VAE 权重对照真实视频编码。[验证记录](hyper-embodied-training-plan.md#fastwam-eager-vae-训练入口) |

这些实验来自不同开发阶段。当前版本仍待统一完成完整权重的多卡训练、吞吐与显存测量，以及多任务、多回合闭环评测。单步对照检验训练实现是否保留原目标，单回合试跑检验导出和环境能否连通，完整闭环评测检验控制效果和鲁棒性。
