# B-02 专题 · 具身训练数据处理与自动优化

[总体计划](MASTER_PLAN.md) · [进度](STATUS.md) · [研究问题](RESEARCH_QUESTIONS.md) · [上游证据](REFERENCES.md)

**目标是让 LeRobot Reader、Official Reader、Hyper Reader 在同一训练任务中可选、可比、可独立演进。** 四份配方都能从 LeRobot 读取轨迹。本专题研究在什么访问模式、算力规模和内存预算下，改造现有读取器、复用模型官方实现或开发 Hyper 组件，能够让同一训练任务更快完成。E01 是第一项诊断，研究范围还包括数据供给与并行执行的相互影响，以及经验能否迁移。

## 三套 Reader 如何切换

| Reader | 职责 | 计划中的配置值 | 交付边界 |
|---|---|---|---|
| **LeRobot Reader** | 通用基线 | `lerobot` | 现有 `build_lerobot_dataset` 保持可用，旧配方无需修改 |
| **Official Reader** | 模型官方实现，提供正确性及性能对照 | `official` | 由模型名和上游版本确定适配器，保留原生行为并声明可比条件 |
| **Hyper Reader** | 自主研发、支持深度优化的数据处理实现 | `hyper` | 自主控制读取计划、批量解码、缓存和并行分发，可复用现有底层库 |

```mermaid
flowchart TD
    A[轨迹数据与模型采样需求] --> B[统一请求与后端选择]
    B --> C[LeRobot Reader]
    B --> D[Official Reader]
    B --> E[Hyper Reader]
    C --> F[样本与时序一致性检查]
    D --> F
    E --> F
    F --> G[模型处理器与组批]
    G --> H[分布式训练]
    H --> I[独立精度与性能评测]
```

图中三个分支表示三种可选实现。每次运行只使用其中一个。RSI 在实验之间选择后端、调整执行策略或提交候选代码，评测端固定输入和判题规则。记录实际命中的类、版本和配置。缺少官方依赖或后端不支持该格式时明确报错，不能静默回退到通用基线。

当前四份配方仅接入第一条路径。表中配置值为接口草案，不能直接用于现有 YAML。未来扩展 RLDS 时分别声明各后端支持范围。一次对照只切换一个因素，避免同时改变存储格式与读取实现。

## 1. 从一次机器人操作理解数据链路

一段连续示范称为 episode。以其中时刻 t 为锚点，同一条训练样本可能需要多路摄像头的画面、当前状态、指令和从 t 开始的一段动作。模型决定需要哪些字段和时间点，Reader 负责找到它们，Processor 再把它们转换成模型输入。切到另一条轨迹时，不能把下一条轨迹的开头当作上一条的未来。

以当前 [OpenWAM-α 配方](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/openwam_alpha/recipes/libero.yaml) 为例。在轨迹内部，动作偏移为 0～31，两个相机各取 0、4、…、32 共九帧。锚点从 0 变到 1 时，每路没有相同的目标帧；变到 4 时，每路有八帧相同。压缩视频可能还要从关键帧解码中间帧，目标帧重叠率不能直接换算成解码节省量。

| 层次 | 当前分支的职责边界 | 需要观察什么 |
|---|---|---|
| 存储格式 | LeRobot v3 以元数据描述轨迹边界、字段和帧率，配合表格数据及视频 | 数据版本、相机标识、时间基准和编码方式 |
| 时间窗口 | [trajectory.py](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/data/embodied/trajectory.py) 或 [processor.py](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/data/embodied/processor.py) 定义各字段的源帧偏移 | 锚点、实际源帧、补齐位置和动作掩码 |
| 数据读取 | [dataset.py](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/data/embodied/dataset.py) 解析 split、校验字段，按 fps 换算时间偏移，构造 HF LeRobotDataset | 取数、定位、解码、请求次数和实际解码量 |
| 变换与组批 | [camera.py](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/data/embodied/camera.py)、模型处理器和 [batching](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/data/batching) 负责画布、归一化、组批与输入组织 | 区分逐样本和逐批处理，核对 dtype、像素、状态和标签 |
| 训练 | VLA 走 VLM 路径，WAM 走 DiT 路径 | 等待是否暴露在训练关键路径、各 rank 步时、监督数量与损失 |

### 四条路径和官方实现有什么差别？

| 模型 | 当前分支 | 官方参考及对照重点 |
|---|---|---|
| [OpenWAM-α](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/openwam_alpha/recipes/libero.yaml) | TrajectoryWindow 处理相机画布、状态和动作投影，再交给 DiTBatch | F08 的 LiberoDataset 继承 LeRobotV3Reader。比较相机、时间索引和轨迹尾部处理 |
| [GR00T N1.7](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/groot_n17/recipes/libero_spatial.yaml) | 按策略配置生成偏移，ProcessorBatch 提供 action_mask | F09 的官方训练栈提供 fast 和 stock。比较分片、按需解码和打乱缓冲区 |
| [FastWAM](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/fastwam/recipes/libero_spatial.yaml) | VideoActionProcessor 组合官方处理器和相机画布 | F10 在仓内维护 Dataset。留出任务只记录入口，不提前调参 |
| [π0.5](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/pi05/recipes/libero_spatial.yaml) | 浮点图像输入，使用策略处理器和动作计数 | F11 的 openpi 有 LeRobot 与 RLDS 两条路径。留出任务只核对接口 |

表中是源码观察。尚未比较各实现的实际性能。兼容同一存储格式不保证能直接替换 Reader，更不保证模型获得的样本相同。

## 2. 统一接口与实现边界

- **后端选择**。计划通过统一工厂按 `reader_backend` 和模型标识分派。适配器声明处理器已执行的步骤。若官方实现无法拆出独立 Reader，改做整条数据链路对照，单列结果。
- **输入约定**。每条请求携带数据版本、episode、锚点、字段、相机和时间偏移。适配器声明支持的格式、随机访问、批量读取和顺序保证。RLDS 先做调研，流式接口不强行改成随机索引接口。
- **输出约定**。保留样本 ID、实际帧索引或时间戳、有效位、补齐规则和原始字段。不同实现若已完成拼图或归一化，在最后一个共同语义边界比较，禁止重复处理。
- **允许改变**。预取深度、线程配置、批量解码、缓存、请求合并和并行组内分发。内部可重排物理读取，交付训练的样本顺序及增强随机源必须可重放。跨 rank 复用须计入新增通信与同步。
- **暂不共享**。不同随机增强后的结果、训练中参数会更新的编码器输出，以及依赖相邻帧上下文的单帧 latent。任何更深层缓存都需另证等价。

## 3. 研究顺序与阶段产物

| 子任务 | 阶段 | 关键问题 | 可验收产物 |
|---|---|---|---|
| D1 | P1 | LeRobot v3 与 RLDS 如何表达 episode、时间戳和动作？ | 同一示范的字段映射表，标出不可直接转换的字段 |
| D2 | P1 | 一次请求如何变成 RGB、状态、动作与 mask？ | 从索引到样本的调用链及首、中、尾样本检查 |
| D3 | P1 | 官方面对哪些问题引入专用 Reader？ | F08～F11 固定版本对比表，区分源码事实和动机假设 |
| D4 | P1 | 哪些步骤在 worker、主进程和设备上执行？ | VLA 与 WAM 各一张实测调用链，标明需补的观测点 |
| D5 | P2～P3 | 读取、处理、通信中哪项真正拖慢训练？ | E01 轨迹、单机配对结果、资源允许时的多机复核及 E02 判题负例 |
| D6 | P3 | 现有配置、官方适配或独立组件，哪一层足够？ | 接口草案和有证据的选型决定，确定 Hyper Reader 的最小实现范围 |
| D7 | P4 | 最小候选能否在同等条件下稳定获益？ | 单一改动、回归测试、开关、复测记录。无收益时记录原因并停止扩展 |
| D8 | P4～P5 | Agent 怎样选择候选并淘汰无效方案？ | 可重放的提案、裁决、回退与经验包，含一次失败案例 |
| D9 | P6～P7 | 新任务是否更快达标？ | E03/E04 独立对照、消融、负迁移分析和论文证据表 |

D1～D9 只在 B-02 内使用，完整编号写作 B-02/D1 等。D-01～D-08 仍指项目的 Benchmark 工作包。

## 4. D5 的统一对照协议

**三条候选路径**。A 为 LeRobot Reader，B 为 Official Reader，C 为 Hyper Reader。先做 A/B，无法保证同一输入时只报告差异。优先 OpenWAM-α 与 GR00T，保留另外两套配方做迁移验证。

| 对照 | 固定项与测量 | 允许得出的结论 |
|---|---|---|
| 固定顺序回放 | 固定数据快照、样本清单、增强、解码精度、CPU、存储和设备预算。分别测冷启动与稳态 | 同工作量下，某个读取实现的耗时或资源差异 |
| 原生策略运行 | 保留各自分片和 shuffle，记录样本覆盖、重复率、任务分布与顺序 | 各自默认策略的系统表现。顺序不同不能归因于 Reader 单项 |
| 端到端配对 | 基线与候选交替运行，完整更新计时含取数、梯度累积与同步。另测预先准备的同内容 batch 回放 | 数据等待可消除的空间及实际训练收益。回放只作诊断 |

- 冻结训练清单及判题器后再采数。基线的单步冒烟配置不足以测吞吐。沿用 [E01](hyper-embodied-training-plan.md#六具身训练-rsi-研究计划) 的预热、三组配对及复测规则。分开记录首次启动、吞吐、等待 p50/p95、峰值内存和各 rank 步时，注明样本数。
- 在指定统计范围内，重复请求率为 1 减去唯一有效源帧数除以有效请求数。按 worker、rank 和共享组分别统计，排除 padding，零分母记为不可用。解码器无法报告实际解码量时写未知。不要用请求量代替解码量。
- 同时测试单进程、单机多卡和条件允许时的跨机配置。记录 worker 总数、线程、存储带宽、缓存容量和并行拓扑。仅在相同逻辑样本与有效全局 batch 下比较吞吐。
- 判题覆盖帧错位、跨 episode、错误 mask、动作归约和漏更新。固定训练随机源，逐层比对输入、损失、梯度和参数更新。像素格式不同先在共同边界核对。长程效果或分布变化另做受控训练与策略评测。

### D6 如何决定Hyper Reader 的首批能力

1. **先看关键路径。** 若预制 batch 回放的收益未超过基线波动，记录负结果，停止该负载的专项加速试验。
2. **再找最小改动。** 取数等待明显但复用率低，优先调后端与预取。官方路径若已经稳定解决问题，先采用薄适配。每次只改一个因素。
3. **最后验证新方法。** 若固定顺序下仍有重复解码，尝试同一 worker 内合并重叠请求、按原序还原。在跨卡冗余显著时单独评估并行组分发。按原始、仅数据、仅并行、联合四组检验额外收益。
4. **决定是否保留。** 仅当等价检查通过、端到端收益超过预先标定的波动范围、内存与通信不超预算时保留。若优势只来自改变采样，转入独立算法研究。

## 5. 从工程结果到研究结论

每轮把观测、候选、适用条件、反例、卡时和判题结果一起记录。经验可以是“发现等待后先检查预取路径”，也可以是“窗口在本地几乎不重叠时跳过缓存”。只有 [RQ5 对照](RESEARCH_QUESTIONS.md) 显示在新任务上减少试错，才能支持经验迁移的主张。

技术报告依次记录数据语义、源码差异、性能归因和选型决定。论文优先检验自动选择策略能否降低新任务达标成本。独立数据优化方法若有稳定收益，再与现有方案查重并单独消融。
