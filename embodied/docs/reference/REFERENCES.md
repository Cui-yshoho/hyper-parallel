# 动态参考库 · 模型、训练框架与 RSI

初始整理 2026-12-15 · 当前 P1 · [研究问题](RESEARCH_QUESTIONS.md) · [任务](TASKS.md) · [进度](STATUS.md)

本表按当前研究问题安排阅读和复现顺序。**优先级决定先看什么，证据状态决定结论可以写到哪里。** 初始记录沿用已有技术报告和配方，未对全部外部项目重跑实验。编号稳定，调整优先级不改编号。

[技术对照与实验设计](../DESIGN_NOTES.md) 汇总了框架对照、训练分支依赖和独立复测方法。

## 先读哪几份

第一遍沿 M01 → F01 → M02 追踪一次样本如何变成训练目标。第二遍对照 R01 与 R02，区分“Agent 做了什么”和“程序验证了什么”。再用 F03 检查拟议贡献是否已有同类工作。读完一项写出一个可核查结论、一个未知点和一个可执行的验证。

| 优先级 | 纳入依据 | 调整条件 |
|---|---|---|
| P0 本轮必读 | 直接影响当前题的输入、判题、基线或创新性 | 完成验证并写入协议后可降为 P1。新增强对照即使尚未复现也应优先核查 |
| P1 下一步对照 | 高度相关，但依赖数据、设备或前置实验 | 瓶颈吻合、进入对应阶段、上游修复影响基线时升 P0 |
| P2 持续跟踪 | 跨领域启发或当前任务暂未覆盖 | 有可迁移机制及对照设计时升 P1。失效来源保留历史并标明替代项 |

证据分为「线索」「原文」「代码」「复现」「独立复核」。代码可说明接口或算法路径，不能证明本地性能。仓库快照或论文引用需要记录对应版本。独立复核须能从干净环境复跑。影响力只作同等条件下的排序参考，优先考虑实际采用范围、是否有独立复现和是否覆盖新的架构类型。

## 模型与数据语义

| 编号 | 级别 | 一手资料 | 当前证据与用途 | 下一次调整触发点 |
|---|---|---|---|---|
| M01 | P0 | [OpenWAM](https://github.com/OpenWAM-Official/OpenWAM) · [论文](https://arxiv.org/abs/2609.07398) | 分支代码 · E01 核对窗口、相机、视频动作损失 | 窗口口径固定后转入基线跟踪 |
| M02 | P0 | [GR00T N1.7](https://github.com/NVIDIA/Isaac-GR00T) · [本地配方记录](groot-n17-recipe.md) | 分支代码 · E02 核对动作 mask 与归约分母 | 负例覆盖通过后降级 |
| M03 | P1 | [FastWAM](https://github.com/yuantianyuan01/FastWAM) · [论文](https://arxiv.org/abs/2603.16666) | 分支代码 · E03 关注视频监督与动作预测 | P6 由评测端核查，不向开发端输入留出优化方案 |
| M04 | P1 | [π0.5](https://arxiv.org/abs/2504.16054) · [openpi](https://github.com/Physical-Intelligence/openpi) | 分支代码 · E04 关注动作块与随机时间步 | P6 核对版本，隔离优化经验 |
| M05 | P1 | [Cosmos Bridge 动作条件训练](https://github.com/nvidia-cosmos/cosmos-predict2.5/blob/main/docs/post-training_video2world_action.md) · [Cosmos 3 配方](https://github.com/NVIDIA/Cosmos/blob/main/COOKBOOK.md) | 已核公开指南，未在昇腾复现。供[视频候选题](DESIGN.md)核对动作时间对齐与训练入口 | 首轮复现时核对权重版本、训练步时与视频质量 |
| M06 | P2 | [V-JEPA 2](https://github.com/facebookresearch/vjepa2) | 线索 · 表征预测的训练目标不同 | 纳入非生成式世界模型时 |
| M07 | P0 | [π₁ 技术报告](https://www.pi.website/download/pi1.pdf#page=4) · [官方介绍](https://www.pi.website/blog/pi1) | 原文 · 图 3、§3.1–3.4、图 17。动作与视频联合训练、非对称注意力、生成与价值专家共享主干 K/V。RQ4 的依赖分析参考 | 设计分支调度前核对梯度路径，未复现并行性能 |
| M08 | P0 | [Knowledge Insulating Vision-Language-Action Models](https://www.pi.website/download/pi05_KI.pdf) · [作者说明](https://www.pi.website/research/knowledge_insulation) | 原文 · π₁ 文献 [30]。离散动作监督主干，连续动作专家读取停止梯度的 K/V。RQ2 检查是否意外改变梯度路径 | 对照原模型逐项检查专家损失与主干损失的梯度，不能擅自为其他模型增删梯度隔离 |
| M09 | P1 | [通义 Qwen-Robot Suite](https://qwen.ai/blog?id=qwen-robotsuite) · [RobotManip](https://github.com/QwenLM/Qwen-RobotManip) | 模型与数据表示参考。未确认完整训练实现 | 发布可训练版本后复核 |
| M10 | P1 | [LeanWAM](https://arxiv.org/abs/2612.02077) | FastWAM 视频分支深度消融，属于算法改变 | 分析分支计算占比时核对 |
| M11 | P0 | [Bridge 实验配置](https://github.com/nvidia-cosmos/cosmos-predict2.5/blob/102f0328d5269c12a177c557b72983e28ade8569/cosmos_predict2/experiments/base/action.py) · [数据读取](https://github.com/nvidia-cosmos/cosmos-predict2.5/blob/102f0328d5269c12a177c557b72983e28ade8569/cosmos_predict2/_src/predict2/action/datasets/dataset_local.py) · [动作编码](https://github.com/nvidia-cosmos/cosmos-predict2.5/blob/102f0328d5269c12a177c557b72983e28ade8569/cosmos_predict2/_src/predict2/action/networks/action_conditioned_minimal_v1_lvg_dit.py) | 核对窗口、动作构造与每组 4 步动作的重排 | 训练输入验收 |
| M12 | P1 | [视频编码器](https://github.com/nvidia-cosmos/cosmos-predict2.5/blob/102f0328d5269c12a177c557b72983e28ade8569/cosmos_predict2/_src/predict2/tokenizers/wan2pt1.py) · [分块配置](https://github.com/nvidia-cosmos/cosmos-predict2.5/blob/102f0328d5269c12a177c557b72983e28ade8569/cosmos_predict2/_src/predict2/action/configs/action_conditioned/net.py) | 序列长度推算，需用实际输入复核 | 切换分辨率、相机布局或编码器时 |
| M13 | P0 | [Cosmos 动作条件前向](https://github.com/nvidia-cosmos/cosmos-predict2.5/blob/102f0328d5269c12a177c557b72983e28ade8569/cosmos_predict2/_src/predict2/action/models/action_conditioned_video2world_rectified_flow_model.py) · [视频损失](https://github.com/nvidia-cosmos/cosmos-predict2.5/blob/102f0328d5269c12a177c557b72983e28ade8569/cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow.py) | 条件帧处理、速度目标与时间权重 | 视频训练验收 |
| M14 | P1 | [FastWAM 双分支损失](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/src/fastwam/models/wan22/fastwam.py) · [调度器](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/src/fastwam/models/wan22/schedulers/scheduler_continuous.py) | 分别核对视频、动作预测与损失权重 | 联合训练验收 |
| M15 | P0 | [GR00T N1.7 动作头](https://github.com/NVIDIA/Isaac-GR00T/blob/83485ee431d67abd90f3d7032e917df368bef05f/gr00t/model/gr00t_n1d7/gr00t_n1d7.py) | 核对动作速度预测与掩码归约 | 动作训练验收 |

## 训练框架与系统

| 编号 | 级别 | 一手资料 | 当前证据与用途 | 下一次调整触发点 |
|---|---|---|---|---|
| F01 | P0 | [LeRobot 数据规范](https://github.com/huggingface/lerobot/blob/main/docs/source/lerobot-dataset-v3.mdx) · [数据入口](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/data/embodied/dataset.py) | 代码 · 时间戳、视频读取和 episode 边界 | Reader 或解码后端变化立即复核 |
| F02 | P0 | [HyperParallel 训练方案](hyper-embodied-training-plan.md) · [原始提交](https://github.com/Cui-yshoho/hyper-parallel/commit/8dc93d2a1135e72cb8dcd53a1950386ae74c95bc) | 分支代码 · 确定已有能力、训练入口与复跑范围 | Trainer、损失或配方改变时重建基线 |
| F03 | P0 | [LoongForge-Embodied](https://arxiv.org/abs/2611.25460) | [官方实现](https://github.com/baidu-baige/LoongForge/blob/master/README_zh.md) · 已核原生并行后端与冻结特征缓存，未复现性能 | P2 前核验是否能作为同任务对照 |
| F04 | P1 | [MegaScale-Data](https://i2.cs.hku.hk/~cwu/papers/jtzhao-eurosys26.pdf) | 原文 · 混合并行数据分发与负载均衡 | 发现跨 rank 冗余或负载偏斜时 |
| F05 | P1 | [LongVILA](https://arxiv.org/abs/2408.10188) | 原文 · 视觉编码与序列并行 | 视频长度或两阶段负载差异主导时 |
| F06 | P1 | [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) | 分支代码 · 闭环任务与仿真条件 | 训练语义变化或开始验证策略质量时 |
| F07 | P2 | [RLinf](https://github.com/RLinf/RLinf) | 线索 · 训练与环境交互调度 | 研究范围扩展到在线强化学习时 |
| F08 | P0 | [OpenWAM LIBERO](https://github.com/OpenWAM-Official/OpenWAM/blob/74457862cd39f4f0147e99eced627931a5617ed1/openwam/dataloader/libero.py) · [V3 Reader](https://github.com/OpenWAM-Official/OpenWAM/blob/74457862cd39f4f0147e99eced627931a5617ed1/openwam/dataloader/bases/lerobot_v3_reader.py) | 代码 · 追踪窗口与多相机读取 | D5 核对同样本回放 |
| F09 | P0 | [GR00T 加载配置](https://github.com/NVIDIA/Isaac-GR00T/blob/83485ee431d67abd90f3d7032e917df368bef05f/gr00t/configs/finetune_config.py) · [快速分片实现](https://github.com/NVIDIA/Isaac-GR00T/blob/83485ee431d67abd90f3d7032e917df368bef05f/gr00t/data/dataset/fast_sharded_dataset.py) | 代码 · fast 与 stock 的采样、解码和分片差异 | 能否固定样本清单决定对照层级 |
| F10 | P1 | [FastWAM 仓内 Dataset](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/src/fastwam/datasets/lerobot3/lerobot_dataset.py) | 代码 · 只登记接口 | E03 的评测端复核 |
| F11 | P1 | [openpi 数据入口](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/training/data_loader.py) | 代码 · LeRobot 与 RLDS 路径 | E04 的评测端复核 |
| F12 | P0 | [RLDS 规范](https://github.com/google-research/rlds) | 待读 · 对照 episode、step 及终止语义 | D1 字段映射完成后降为 P1 |
| F13 | P1 | [逐际动力 FluxVLA](https://github.com/FluxVLA/FluxVLA) | 核对统一配置与模块接口，未复现实机部署 | 训练接口评审 |
| F14 | P1 | [NVIDIA GR00T 2 技术报告 K.4](https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf#page=130) | 批次准备与设备等待口径不同，非本项目基线 | 视频数据路径分析 |
| F15 | P1 | [DSV 视频 DiT 训练实验](https://arxiv.org/html/2502.07590v1) | 32 卡 CP=4、64 卡 CP=8 的长序列实验，稀疏算法收益不能直接套用到 Cosmos | 长序列扩展评测 |

## 题目级证据

[RSI 题目参考库](rsi-tasks/README.md)按具体题目记录工作量、可改范围、评分实现和迁移边界，和这里的项目级资料同步复核。

## RSI 与实验评测

| 编号 | 级别 | 一手资料 | 当前证据与用途 | 下一次调整触发点 |
|---|---|---|---|---|
| R01 | P0 | [HyperInfraRSI](https://arxiv.org/abs/2612.05885) · [控制器快照](https://github.com/mindspore-ai/hyper-parallel/tree/654449c7e/.agent/skills/mfu-riser) | 原文与上游代码 · 证据、计时和经验更新，独立于本分支 | P3 前核对可复用检查和适配成本 |
| R02 | P0 | [ResearchBoost-Agent 与 RSI-Infra Bench](https://github.com/DAGroup-PKU/ResearchBoost-Agent) | 项目说明 · 冻结判题器与错误注入 | 判题器设计或基准任务更新时 |
| R03 | P0 | [AutoResearch](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/README.md) · [试验规则](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/program.md) · [数据与评测](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/prepare.py) · [可编辑实现](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/train.py) | 已核源码，未复现。借鉴单智能体保留与回滚，固定训练工作量后比较吞吐 | 第 2 周验证试验循环，第 4～5 周作为单智能体对照 |
| R04 | P1 | [RedRSI-Serve](https://github.com/redai-studio/RedRSI-Serve) | 原文与项目说明 · 实验排队、热更新和工作流复盘 | 启动和排队占主要预算时。推理收益不可外推到训练 |
| R05 | P0 | [Ultrafast-Bench](https://github.com/ultrafast-bench/ultrafast-bench) · [T06 固定版本与判题分析](rsi-tasks/T06-ULTRAFAST.md) · [原发布帖](https://x.com/A_Suozhang98/status/2131437319861477815) | 已核源码，未复现 · RQ2 修改范围、独立计时与隐藏评测 | E02 负例标定前复核，不引用推理提速作为训练目标 |
| R06 | P2 | [Evolving Infra](https://arxiv.org/abs/2611.12304) | 原文 · 运行时自适应调度 | 引入在线服务场景时，单列于训练 RSI 之外 |
| R07 | P1 | [OpenBMB ForgeTrain](https://github.com/OpenBMB/ForgeTrain) · [分阶段验收说明](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/README.md) · [训练入口](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/__main__.py) · [技术报告](https://arxiv.org/abs/2609.13645) | RQ2、RQ3 · v0.1.0 项目说明与代码静态核对。参考先对齐前反向和多步更新、再筛选算子、合入后回跑长训的流程。已公开 MiniCPM4 训练引擎，配套 Harness 仍标注待发布 | P3 复核或 Harness 发布时，检查局部提速但端到端退化的候选能否被拦截。H100 的 MFU 和误差阈值不沿用 |
| R08 | P1 | [MineBrew 训练闭环](https://github.com/NVlabs/MineBrew/blob/724df45927c74d1f267b32d0d43f3f4ad60851c2/docs/concepts.md) · [示例配置](https://github.com/NVlabs/MineBrew/blob/724df45927c74d1f267b32d0d43f3f4ad60851c2/examples/skill2env/README.md) · [Skill2Env](https://github.com/NVlabs/Skill2Env/blob/a99ad513b438021ed384c60b0a6bdf650afe0a2a/README.md) | RQ2、RQ3 · 已核官方文档与配置，未复现。参考按任务分组记录尝试、轨迹与评分。Lite 的 1,508 题包含在全集 7,496 题内 | 设计轨迹记录与留出评测时复核。终端任务得分不代表具身训练吞吐 |
| R09 | P0 | [LARK-AI-Lab Recurva](https://github.com/LARK-AI-Lab/Recurva) · [嵌套循环](https://github.com/LARK-AI-Lab/Recurva/blob/main/docs/source_en/guides/nested-layers.md) | 区分改写程序与改写优化方法，未复现 | 工作流版本对照设计时 |
| R10 | P1 | [MiniMax M2.7](https://www.minimax.io/blog/minimax-m27) · [M4](https://www.minimax.io/blog/m4) | 官方研究说明。失败轨迹复盘、工作流改写与训练监控 | 评估工作流演进时 |
| R11 | P1 | [OpenAI × Etched](https://openai.com/index/faster-inference-with-etched/) | Kimi-K3 Gated MLA 的估算性能上限，限目标推理算子 | 设备算子生成时 |
| R12 | P1 | [Han Xiao 低成本实验配置](https://github.com/hanxiao/low-budget-high-performance) | 硬件选型与小规模初筛经验，不设统一显存占用率门槛 | 排查实验资源开销时 |
| R13 | P2 | [Anthropic 研究工具使用范围公告](https://www.anthropic.com/news/expanding-safeguards-ai-research) | 工具可用性背景，非 RSI 效果证据 | 选定模型与版本时以最新条款核对 |
| R14 | P2 | [SuJinYan123 原帖](https://x.com/SuJinYan123/status/2134317441354506363) | 未能读取正文，不据此作技术归因 | 取得原文后复核 |
| R15 | P2 | 讨论摘录 · PyTorch is the language to say “what you want”, but not necessarily the production language. | 观点，原始出处未核实，不归因于特定作者或团队 | 仅供框架设计讨论 |

## 持续更新流程

1. 每周研究例会及 P1、P3、P5、P6 结束前，按模型、框架、RSI 三组扫描论文修订、官方仓库 releases、训练脚本与评测协议。出现推翻当前假设的新结果立即复核。没有变更也记检查范围和日期。
2. 新条目先写关联 RQ、可检验结论、来源版本、适用条件及限制。优先追到论文或官方代码。缺少可验证证据先记线索。新版本不得覆盖旧实验引用的快照。
3. 每次复核回答三个问题。它会改变哪项实验？证据是否足够？如果升为 P0，本轮哪些工作可以暂缓？调整理由和下次检查条件写入下表；改变研究范围则追加[决策记录](DECISIONS.md)。
4. 每轮评测前将资料库 commit、允许 Agent 阅读的条目、论文版本、代码 SHA 和经验包版本写入实验清单。已开始的对照组保持同一快照。发现数据或判题错误时作废受影响结果，另起版本重跑。
5. 更新 [STATUS](STATUS.md) 中的下一复核日。由当轮负责研究的成员或获授权的 Agent 执行，不会自动联网或改写仓库。

| 日期 | 条目与变化 | 原因及影响 | 下次复核 |
|---|---|---|---|
| 2026-12-15 | 建库，M01/M02、F01/F02/F03、R01/R02 为 P0 | 优先核对训练语义、现有工作及可信评测。保留 M03/M04 用于独立测试 | 2026-12-22 或 P1 结束，取较早者 |
| 2026-12-15 | 新增 F08～F12，F08、F09、F12 列入 P0 | 支撑 B-02/D1～D5 的格式与官方实现对照。F10、F11 限于接口登记 | D1 结束复核格式，D5 结束复核读取后端 |
| 2026-12-16 | 新增 R07 ForgeTrain，列入 P1 | 用于设计候选合入后的回归验证。尚未复现，具身任务仍按 B2 等价训练吞吐计分，执行原有精度与策略验收 | 2026-12-22 或 P1 结束时检查发布状态，P3 复核流程 |
| 2026-12-18 | R05 由 P2 升至 P0，新增 T06 | 已取得公开题面和评分源码，优先核对受保护文件与独立验收，暂缓推理榜单复测 | 2026-12-22 或 E02 标定前，取较早者 |
| 2026-12-18 | M07 π₁、M08 Knowledge Insulation 列为 P0 阅读资料 | 补齐联合生成的前向与反向依赖依据，先核对模型语义，暂缓新增模型复现。GR00T 候选题保持不变 | 2026-12-22 或分支调度验证前，取较早者 |
| 2026-12-21 | 新增 R08 MineBrew 与 Skill2Env，列入 P1 | 用于区分任务采样、评分和模型更新。当前具身优化仍按原协议验收 | 2026-12-22 或轨迹格式确定前复核 |
| 2026-12-21 | M05 从 P2 调至 P1 | 视频方向已有具体配方，优先做可行性核对。保留 GR00T 基线计划 | 视频候选题首次选型评审 |
| 2026-12-21 | 增补 M09～10、F13～14、R09～15 | 形成具身框架与 RSI 技术对照，区分实验、观点和工具政策 | 六周实验设计评审前 |
| 2026-12-21 | R03 从 P1 调至 P0 | 增加可独立运行的单智能体对照设计，区分单轮训练时间与总搜索预算 | 第 2 周联调前 |
| 2026-12-22 | 补充 M11、M12、F15 | 区分 Bridge 短窗口配置、长序列推算与公开实测 | 首次复跑时核对输入形状 |
