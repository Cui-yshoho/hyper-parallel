# 独立具身训练框架 · RSI Pipeline 与 Benchmark 设计

[开发任务表](IMPLEMENTATION_TASKS.md) · [总体方案](DESIGN_NOTES.md) · [实验进展](STATUS.md) · [独立验收协议](ACCEPTANCE.md)

**具身框架独立建仓，首版默认使用 HyperParallel。正式题目由人制定，Agent 自主优化，独立评测端验收。** 开放题允许替换训练后端，候选只需遵守题面约定的训练语义、资源限制和交付接口。

本文是新仓设计草案。四套配方的接入与历史验证见[当前进展](STATUS.md)。下文引用的 Harbor 与 RSI-Infra Bench 代码属于上游实现，新仓接口、昇腾适配和评测题均待实现与标定。

## 1 整体架构与仓库边界

用户从 AI 会话或模型页启动任务。框架维护者提前发布配方和评测模板，用户无需编写题目、测试脚本或并行配置。常规训练直接执行配方，性能优化由自研 RSI Pipeline 负责，Benchmark 可独立接入其他 Agent。

```mermaid
flowchart TD
    U["AI 会话或模型页"] --> S["任务服务"]
    S -->|常规训练| T["训练作业入口"]
    S -->|优化需求| P["自研 RSI Pipeline"]
    P -->|候选方案| T
    T -->|开发集结果| P
    T --> A["统一训练器 Trainer"]
    A --> H["默认后端 HyperParallel"]
    A --> N["原生 PyTorch 适配"]
    T -->|开放重构| O["外部专用训练工程"]
    P -.->|按需调用| I["HyperInfraRSI 工具"]
    P -->|提名工程| J["独立评测端"]
    B["人工审核的题目与基线"] --> J
    J --> D["验收报告与工程交付"]
    T -->|常规训练| W["模型与检查点"]
```

| 新仓模块（拟） | 维护职责 | 与其他项目的关系 |
| --- | --- | --- |
| `training/` | 统一 Trainer、模型适配、轨迹窗口、训练配方、策略导出与评测 | 首版接入 HyperParallel。通过启动、恢复、导出接口接入 PyTorch 或专用训练工程 |
| `rsi/` | 任务管理、诊断、候选生成、试验执行、回退、经验与工程交付 | 自主维护优化流程，按需调用 HyperInfraRSI |
| `bench/` | 题面、公开样例、工作量定义、正确性检查与计分协议 | 优先采用 Harbor 运行标准题。隐藏样本、冻结参考和正式成绩由独立端保管 |
| `integrations/` | 训练后端、评测环境与 Agent 的适配器 | 隔离上游版本变化。基础训练无需安装 Harbor 或 HyperInfraRSI |

新仓独立发布安装包、兼容矩阵、模型文档与贡献指南，统一接收模型适配和性能问题。通用分片、通信和数据调度能力继续在 HyperParallel 维护。

迁移先选 GR00T 和 OpenWAM-α。新仓先接管配方和入口，通过现有 Hyper 分支运行。逐项列出依赖的内部接口，补齐公共接口后迁出模型适配。以新环境能独立安装、完成同输入对照并恢复检查点为首次发布条件。每个模块只保留一个维护源。

<a name="unified-trainer"></a>

### 1.1 一个 Trainer 管理三类训练

新仓对外统一使用 **`Trainer`**。包名已经标明项目归属，调用方通过配方选择动作预测（VLA）、视频预测（WM）或视频与动作联合预测（WAM）。

三类任务都需要取数、前向、反向、梯度累积、参数更新和断点恢复。模型之间变化最大的是输入如何变成训练目标，以及各子模块如何装载和分片。首版只维护一套默认更新循环，内部按以下职责分工。

| 组件 | 负责的决定 | 以 OpenWAM-α 为例 |
| --- | --- | --- |
| 统一训练器 `Trainer` | 何时反向、同步梯度、裁剪、更新参数和保存进度 | 每个微批反向一次，累积完成后统一更新，记录视频和动作损失 |
| 训练步骤 `Executor` | 这一批数据经过哪些计算，得到什么损失 | 调用条件编码和原生联合前向，返回可反向的总损失及分项指标 |
| 模型运行管理 `ModelRuntime` | 哪些模块需要加载、冻结、分片，各自使用哪些设备和参数组 | 加载视频主干与动作分支，按配方冻结模块，分片后构建优化器 |

数据管线负责轨迹窗口、组批和预取。训练状态包含模型与优化器状态、学习率进度、随机状态和采样位置。Trainer 决定何时保存，ModelRuntime 负责各模块的分片保存与加载，数据管线恢复采样位置。

### 1.2 一次 OpenWAM-α 更新

```mermaid
sequenceDiagram
    participant T as Trainer
    participant R as ModelRuntime
    participant D as 数据管线
    participant E as Executor
    T->>R: 启动时加载权重、冻结并分片
    R-->>T: 返回模型入口和优化器
    loop 一次更新内的各个微批
        T->>D: 读取同一轨迹窗口
        D-->>T: 双相机画面、状态、动作与掩码
        T->>E: 执行训练步骤
        E->>R: 调用已包装模型的前向
        R-->>E: 原生总损失与分项指标
        E-->>T: 返回反向所需的损失和日志
        T->>T: 按约定缩放损失并反向累积
    end
    T->>R: 完成梯度同步与裁剪，执行更新
    R-->>T: 返回更新状态
    T->>T: 记录步数，按需保存检查点
```

[现有配方](../../../hyper_parallel/models/openwam_alpha/recipes/libero.yaml#L25-L50)将视频和动作损失权重交给原生模型。[前向封装](../../../hyper_parallel/components/modules/objective.py#L46-L61)在分片模型内部调用 `compute_loss`，保留总损失的梯度，分项指标已通过 `detach()` 脱离计算图。迁移时继续用总损失反向，避免重复加权。若上游已完成条件编码或噪声采样，Executor 直接复用，防止同一输入被处理两次。

**接口约定**　拟由 `Executor.training_step(batch, runtime)` 返回损失、归约方式、有效计数和日志。已按原生语义归约的目标只做约定的累积缩放。需要全局均值的目标按对应监督单位统计分子与分母，例如 GR00T 使用有效动作元素数。若各微批有效量不同，先取得完整累积窗口的全局计数，再按后端梯度归约方式缩放。由 Trainer 统一触发反向和更新。

### 1.3 从现有 Hyper 迁移

Hyper 的 [VLMTrainer 初始化](../../../hyper_parallel/trainer/vlm_trainer.py#L51-L91)已经复用 BaseTrainer 的构建步骤，[训练循环](../../../hyper_parallel/trainer/vlm_trainer.py#L264-L324)通过 `get_batch` 和 `forward_backward_step` 连接模型与损失。新仓将模型特有的计算和部署方式分别做成可替换接口，保留已经验证的训练行为。

| 需求变化 | 现有实现 | 新仓修改位置 |
| --- | --- | --- |
| 从 GR00T 换到 OpenWAM-α | 已有策略封装和原生联合损失封装 | 配方选择对应 Executor，复用同一套累积与恢复逻辑 |
| 接入 Cosmos 动作条件视频预测 | 需补视频编码、噪声采样与视频目标 | 在 Executor 中接入官方训练步骤，保持动作作为条件，仅监督视频 |
| 根模块分片改为分支分片 | [原生构建入口](../../../hyper_parallel/models/embodied.py#L295-L331)限制设备网格，四套配方均使用根模块分片 | 在 ModelRuntime 调整包装边界，核对各分支参数收集、释放与梯度 |
| 更换训练后端 | 现有构建路径直接调用 Hyper 分片管理器 | 替换运行管理适配器，复用配方输入和独立验收接口 |

首批迁移先让 `Trainer` 将整个训练循环委托给现有 Hyper 实现，固定 GR00T 和 OpenWAM-α 的输入及更新结果。再逐个迁出训练步骤、模型构建与状态管理，用同一批次对照损失、梯度、参数更新和恢复结果。迁移期间每条路径只有一个循环负责反向和更新。

### 1.4 Cosmos Framework 与 VeOmni 的实现依据

**NVIDIA Cosmos Framework 将训练目标交给 Executor。** [Executor 接口](https://github.com/NVIDIA/cosmos-framework/blob/b52271d822c7559a255a7874011e6a2e115735fc/cosmos_framework/trainer/executor.py#L24-L42)接收批次与迭代编号，返回输出和损失。[MoT 实现](https://github.com/NVIDIA/cosmos-framework/blob/b52271d822c7559a255a7874011e6a2e115735fc/cosmos_framework/trainer/pipelines/mot/executor.py#L2286-L2305)负责编码、按模态采样噪声、拼接序列和计算流匹配损失。[Trainer](https://github.com/NVIDIA/cosmos-framework/blob/b52271d822c7559a255a7874011e6a2e115735fc/cosmos_framework/trainer/trainer.py#L1382-L1409)调用训练步骤，经 `prepare_backward` 处理后执行反向。新仓借鉴这一分工，允许模型保留原生损失定义。

**VeOmni 按子模块管理模型状态。** [Cosmos3 动作训练配置](https://github.com/ByteDance-Seed/VeOmni/blob/c2adfccfc4ef391e6606fc1e7fdba3838a3e903f/configs/seed_omni/Cosmos3/cosmos3_nano/action/train/graph_train.yaml)连接文本编码器、VAE、流连接器、动作模块和 MoT。[OmniModuleRuntime](https://github.com/ByteDance-Seed/VeOmni/blob/c2adfccfc4ef391e6606fc1e7fdba3838a3e903f/veomni/models/seed_omni/omni_module_runtime.py#L475-L506)处理单模块的并行包装，[OmniModelRuntime](https://github.com/ByteDance-Seed/VeOmni/blob/c2adfccfc4ef391e6606fc1e7fdba3838a3e903f/veomni/models/seed_omni/omni_model_runtime.py#L247-L258)聚合优化器。[OmniTrainer](https://github.com/ByteDance-Seed/VeOmni/blob/c2adfccfc4ef391e6606fc1e7fdba3838a3e903f/veomni/trainer/omni/omni_trainer.py#L530-L552)读取总损失与分项计数后统一反向。新仓先借鉴模块管理，保留上游模型已有的前向顺序。

**首版边界**　暂不建设通用计算图调度器。出现跨设备组部署时，ModelRuntime 要增加设备组与通信接口，Executor 要明确特征传输顺序和梯度回传路径。若生成器和策略交替更新，还需扩展 Trainer 的更新计划和断点状态。仅拆分模块不会自动获得跨设备并行能力。

### 开放后端的接口约定

各实现可自行选择训练循环、算子及并行布局。训练后端需提供三类外部接口，评测程序不依赖 Hyper 的 Trainer 对象。

| 接口 | 约定 |
| --- | --- |
| 启动与恢复 | 接收任务清单、初始权重、样本计划、随机种子和输出目录。声明支持的恢复格式及设备要求 |
| 更新检查 | 按逻辑参数名对齐分片、梯度与更新。评测端对照独立输入记录和参考结果，核对全局样本、有效监督量及更新次数 |
| 导出与复跑 | 提供完整启动入口、依赖锁定文件、权重映射及处理器配置。由独立端重载策略，最终耗时由评测端采集 |

## 2 自研 RSI Pipeline

### 2.1 从用户需求匹配已审核任务

> 用分配给我的 8 张昇腾卡，在 LIBERO Spatial 上微调 GR00T。先帮我找一套跑得更快的方案，策略效果要达标。今晚 10 点前结束，把能复跑的工程给我。

AI 从当前项目读取配方、数据和集群配额，将请求整理成一张任务卡。用户在对话中发起任务，或在模型页点击一次「开始优化」。两种入口提交同一份任务，用户无需选择并行参数、编写启动命令或持续保持会话在线。

| 任务卡 | 本次任务 |
| --- | --- |
| 训练对象 | GR00T N1.7、初始权重、LIBERO Spatial 数据版本和评测套件 |
| 优化目标 | 固定有效训练量，缩短从真实取数到参数更新完成的时间 |
| 质量要求 | 沿用已登记的数值容差、收敛要求与 LIBERO 成功率门槛 |
| 资源与停止条件 | 使用已分配的 8 卡，显示截止时间及时区、剩余卡时和预留验收时间。触及任一硬上限即停止 |
| 交付范围 | 返回经复测的训练工程和效果报告。若预算只够短程试验，提前标明只能交付探索结果 |

缺权重、缺资源授权或没有可用的质量标准时，只提示需要补齐的项。已有配方可直接训练，已有作业可从检查点继续，只有用户提出优化目标时才启动搜索。

优先复用相同模型、数据、硬件和协议下已通过验收的工程。确需继续优化时，服务只填充模板允许变化的参数。未覆盖的模型可做探索性诊断，由领域负责人补齐参考实现和质量要求后再进入正式评测。

### 2.2 与会话解耦的实验流程

**AI 负责理解目标、分析证据和提出修改。任务服务负责实际用卡、持久化进度、执行停止条件和交付结果。** 关闭对话后作业持续运行，重新打开可按任务 ID 查询、暂停、恢复或取消。只有训练完成并通过相应验收，任务才显示已验证的优化收益。

```mermaid
flowchart TD
    A["检查资产与预算"] --> B{"有匹配的合格基线？"}
    B -->|无| C["按审核协议复跑参考"]
    C -->|合格| D["定位最慢训练阶段"]
    C -->|不合格或证据不足| X["交付诊断与待补项"]
    B -->|有| D
    D --> E["提出修改并隔离试跑"]
    E --> F{"开发集检查"}
    F -->|错误或退化| G["回退并记录原因"]
    F -->|有效| H["保留可复现候选"]
    G --> K{"继续搜索？"}
    H --> K
    K -->|有预算且有待验证假设| D
    K -->|结束且有候选| J["独立验收一次"]
    K -->|无候选并停止| X
    J -->|通过且有稳定收益| Y["交付优化工程"]
    J -->|未达标或证据不足| X
```

AI 通过工具提交任务、查询进度、暂停、恢复和取消作业，按任务 ID 取回交付件。提交后立即返回任务 ID，界面持续显示当前阶段、资源消耗和最近一次有效结果。用户补充“现在停掉试验，保留最好的版本”时，任务服务停止新试验，区分开发集最优快照和已独立验收版本。修改训练目标、模型或验收标准时创建新任务，避免混用原结果。

| 自研模块 | 关键动作 | 留存结果 |
| --- | --- | --- |
| 任务服务 | 解析目标，固定模型、数据、设备、修改权限、质量门槛和预算。相同提交请求只创建一个作业 | 任务清单、版本、作业 ID |
| 基线管理 | 按代码、依赖、硬件、初始状态、数据与协议查找匹配记录。GR00T 缺合格基线时先对照独立 LeRobot 参考 | 有效基线或阻塞原因 |
| 性能诊断 | 将取数、解码、传输、VAE、主干、动作分支和通信对齐到同一次更新，定位最慢卡实际等待 | 逐卡时间线、待验证假设 |
| 候选生成 | 为每个假设指定允许改动的文件、预期改善的指标和回退条件。首轮优先一次验证一个因素 | 配置差异、代码补丁、父版本 |
| 实验执行 | 在独立工作区启动，先核对输入、梯度与更新，再关闭采集做短程计时。异常时终止整组进程并释放资源 | 检查点、运行日志、耗时和失败成本 |
| 候选选择 | 从开发集通过的版本中提名一个可复跑快照。预留完整验收预算，达到目标、预算不足或无可验证假设时停止搜索 | 唯一提名、停止原因、累计成本 |
| 验收与交付 | 任务服务提交快照，独立端从原始状态重跑，交付服务按结果生成可下载工程和结论。隐藏验收结果不用于本轮再次搜索 | 验收结论、可复跑工程或诊断报告 |

后台记录每次试验占用的设备、起止时间和退出状态，失败与超时都计入成本。恢复时先查询调度器，避免重复占卡。训练恢复需同时还原优化器、随机状态和采样位置。候选失败只回退试验副本，保留用户原始工程。

### 2.3 OpenWAM-α 双相机读取优化

沿用[双相机配方](OPENWAM_CASE.md)。每路窗口包含 9 帧，若相邻窗口只错开一次采样间隔，理论上可共享 8 帧。实际是否能复用，取决于采样顺序和窗口分配。

1. **判断瓶颈。** 对比真实取数与同内容批次回放，关联每卡源帧、解码次数、取数等待和完整步时。回放只用于诊断。
2. **选择改动。** 若重复解码拖慢最慢卡，先试同一进程内的帧复用。若窗口几乎不重叠，转查预取与传输。取数已被计算掩盖时，继续检查 VAE、联合注意力和通信。
3. **验证收益。** 核对两路图像、动作、补齐位和两项损失，再以真实读取计时。只减少解码次数、没有缩短完整更新耗时的方案不计加速。

### 2.4 经验迁移与流程自改进

- **任务内优化**只更新当前工程。每次记录假设、修改、证据和失败条件。
- **跨任务迁移**将通过复测的经验整理成带适用条件、反例和回归测试的 Skill，审核后进入下一版。比较固定流程在有无经验时的首次达标卡时。
- **流程自改进**允许提出新的诊断顺序、候选筛选和停止规则。另开版本，在未参与规则筛选的任务上与固定流程对照，计入规则更新成本。评测目标与判题器始终由任务方维护。

### 2.5 HyperInfraRSI 复用范围

按 [HyperInfraRSI a71bb4f8](https://github.com/mindspore-ai/hyper-infrarsi/blob/a71bb4f8bca901c1592ba8e4a8390339ee2961f0/README.md) 核对。[当前工作流](https://github.com/mindspore-ai/hyper-infrarsi/blob/a71bb4f8bca901c1592ba8e4a8390339ee2961f0/docs/tutorials/workflow.md)由 Codex 或 OpenCode 会话管理试验，任务方独立验收。下表的直接复用指沿用上游工具或函数，尚未在四套具身配方上完成集成测试。

| 接入方式 | 上游能力 | 新仓需要做的工作 |
| --- | --- | --- |
| 直接复用 | [Profile Toolkit](https://github.com/mindspore-ai/hyper-infrarsi/blob/a71bb4f8bca901c1592ba8e4a8390339ee2961f0/infrarsi/tools/profiler/README.md) 离线分析设备空闲、算子与通信等待 | 提供兼容的采集清单。视频源帧、解码进程与训练步的关联由新仓记录 |
| 直接复用 | [step_times](https://github.com/mindspore-ai/hyper-infrarsi/blob/a71bb4f8bca901c1592ba8e4a8390339ee2961f0/infrarsi/agent/harness/measurement.py) 检查各卡记录完整性并取每步最大耗时 | 定义从真实取数至更新完成的计时边界，生成逐卡记录 |
| 直接选用 | [通用 Skills](https://github.com/mindspore-ai/hyper-infrarsi/blob/a71bb4f8bca901c1592ba8e4a8390339ee2961f0/infrarsi/agent/skills/README.md) 的算子融合、激活管理等方法 | 按硬件和任务筛选，补充相机、动作、掩码和视频编码诊断规则 |
| 适配后接入 | [compile_pipeline](https://github.com/mindspore-ai/hyper-infrarsi/blob/a71bb4f8bca901c1592ba8e4a8390339ee2961f0/infrarsi/compiler/api.py) 与 [CompiledTrainer](https://github.com/mindspore-ai/hyper-infrarsi/blob/a71bb4f8bca901c1592ba8e4a8390339ee2961f0/infrarsi/trainer/README.md) | 先对单个可捕获子图验证分支输入、冻结范围和梯度归约。保留原训练路径作对照 |
| 适配后接入 | [离线仿真](https://github.com/mindspore-ai/hyper-infrarsi/blob/a71bb4f8bca901c1592ba8e4a8390339ee2961f0/infrarsi/preflight/README.md) 与[常驻试验](https://github.com/mindspore-ai/hyper-infrarsi/blob/a71bb4f8bca901c1592ba8e4a8390339ee2961f0/infrarsi/preflight/hot_reload/README.md) | 校准设备与算子成本。仅对固定布局且状态兼容的候选热切换。改变进程组、数据管线或无法重置缓存时重新启动 |
| 复用部分检查 | [任务定义](https://github.com/mindspore-ai/hyper-infrarsi/blob/a71bb4f8bca901c1592ba8e4a8390339ee2961f0/infrarsi/agent/harness/baseline.py)与[独立评测](https://github.com/mindspore-ai/hyper-infrarsi/blob/a71bb4f8bca901c1592ba8e4a8390339ee2961f0/infrarsi/agent/harness/acceptance.py) | 沿用工件身份和记录校验思路。上游按固定 token 数计量、交替配对计时。具身评测另行实现有效样本计数、闭环质量检查和前后两次基线复测 |
| 自主开发 | 用户请求到工程交付的全流程 | AI 入口、可恢复任务服务、资源预算、具身诊断、候选选择、独立判题、经验管理与工程打包 |

首版只接入离线分析与计时检查，先用独立进程跑通完整流程。编译、仿真和热更新按实测瓶颈逐项接入，避免新模型接入被图捕获或仿真覆盖率阻塞。

## 3 Benchmark · 人工出题与独立判题

**领域专家决定训练目标和允许改动的范围，评测维护者校准并冻结判题程序。** Agent 可以提出题目草案、生成测试用例和运行公开检查。只有审核后的题目进入正式题库。普通用户选择已发布任务即可。

### 3.1 Harbor 与 RSI-Infra Bench 的分工

[RSI-Infra Bench 的评测协议](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/cfbb5ab6e65528c3f98f61202453303b67a8fb8a/docs/eval-protocol.md)规定每道题的代码版本、训练工作量、设备、数值要求和计时规则。[Harbor](https://github.com/harbor-framework/harbor/blob/b53b8134e1241686dca7759af188f987ecc48e8b/src/harbor/trial/trial.py#L583-L668)负责组织一次 Agent 运行及后续验证。下面按 [LLaVA 题目](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/cfbb5ab6e65528c3f98f61202453303b67a8fb8a/tasks/llava/instruction.md)实际使用的 Harbor 0.24.0 说明接入方式，源码链接均固定到所查版本。

| 执行环节 | 上游实际代码 | 具身框架的实现 |
| --- | --- | --- |
| 定义任务 | [task.toml](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/cfbb5ab6e65528c3f98f61202453303b67a8fb8a/tasks/llava/task.toml) 分开配置 Agent 10 小时、Verifier 4 小时，声明 2 张 H200 和要收集的文件 | 每题分别登记优化预算、复测预算和交付目录。昇腾卡型与设备分配由执行环境适配，不能直接套用 H200 配置 |
| 准备基线 | [entrypoint.sh](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/cfbb5ab6e65528c3f98f61202453303b67a8fb8a/tasks/llava/environment/entrypoint.sh) 在开放给 Agent 前运行准备脚本，成功后写入就绪标记 | 核对权重、数据清单、参考结果和设备，任一不符时停止启动并给出缺失项 |
| 运行 Agent | Harbor [BaseAgent](https://github.com/harbor-framework/harbor/blob/b53b8134e1241686dca7759af188f987ecc48e8b/src/harbor/agents/base.py#L326-L383) 提供 `setup` 和 `run`，后者接收题面、环境与上下文 | 实现 `EmbodiedAgent` 适配器。准备公开工具，调用自研 Pipeline，在分配的环境内试验并持续记录成本。换其他 Agent 时保持题目不变 |
| 公开自测 | LLaVA 的[快速检查与正式检查](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/cfbb5ab6e65528c3f98f61202453303b67a8fb8a/tasks/llava/instruction.md#L75-L89)分开，Agent 不能运行最终模式 | 提供小批次对齐与短程计时。开发结果供选优使用，正式模式由独立端启动 |
| 执行验收 | [test.sh](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/cfbb5ab6e65528c3f98f61202453303b67a8fb8a/tasks/llava/tests/test.sh) 调用 [verify.py](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/cfbb5ab6e65528c3f98f61202453303b67a8fb8a/tasks/llava/tests/verify.py#L150-L195)，后者负责调用 Judge 并转换判定结果 | 验收脚本校验提交物，在干净环境启动候选。独立检查训练量、数值、训练效果和性能 |
| 返回成绩 | [reward 函数](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/cfbb5ab6e65528c3f98f61202453303b67a8fb8a/tasks/llava/tests/verify.py#L47-L66) 要求完整检查通过才接受加速比。[Harbor Verifier](https://github.com/harbor-framework/harbor/blob/b53b8134e1241686dca7759af188f987ecc48e8b/src/harbor/verifier/verifier.py#L243-L268) 读取奖励文件 | 通过时写入数值字段 `accepted` 与 `speedup`。失败原因、曲线、设备和版本单独写入详细报告 |

### 3.2 一道题从发布到验收

产品入口和 Benchmark 共用训练作业入口与公开自测工具。日常训练由任务服务直接调度。正式评测或对照实验由 Harbor 控制单次试验的时限和环境，自研 Pipeline 作为参评 Agent 运行，只能使用题目分配的资源。Harbor 调用独立 Judge，Pipeline 无权选择最终复测结果。

```mermaid
sequenceDiagram
    participant Owner as 出题与评测团队
    participant Harbor as Harbor
    participant Agent as 参评 Agent
    participant Judge as 独立 Judge
    Owner->>Harbor: 发布题面、环境和资源限制
    Owner->>Judge: 冻结参考、容差与隐藏样本
    Harbor->>Agent: 提供题面和可写工作区
    loop 在开发预算内
        Agent->>Agent: 修改工程并运行公开检查
    end
    Agent-->>Harbor: 提名一个完整快照
    Harbor->>Judge: 收集并转交候选工程
    Judge->>Judge: 重建环境并复测
    Judge-->>Harbor: 写入成绩和验收记录
    Harbor-->>Owner: 汇总成本、结果和失败原因
```

LLaVA 采用同容器断网复测，[验收脚本](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/cfbb5ab6e65528c3f98f61202453303b67a8fb8a/tasks/llava/tests/verify.py#L169-L187)清理遗留进程，再以受限用户运行判题任务。具身正式评测优先采用 Harbor 的 [separate 模式](https://github.com/harbor-framework/harbor/blob/b53b8134e1241686dca7759af188f987ecc48e8b/src/harbor/models/task/config.py#L559-L588)。[独立环境执行路径](https://github.com/harbor-framework/harbor/blob/b53b8134e1241686dca7759af188f987ecc48e8b/src/harbor/trial/trial.py#L898-L949)会把声明的产物转交给验收环境，因此提交物必须包含完整代码和构建依赖，不能依赖搜索期间留下的进程、缓存或未提交文件。

新容器只隔离前一轮工作区。验收端还需将候选进程与持有隐藏数据、参考结果和成绩写权限的进程分开。只允许可信评测程序写最终成绩。新环境仍需使用相同设备规格，并在同一复测环境内重跑基线。

### 3.3 首道题 · GR00T 等效训练加速

> 在题目分配的昇腾设备上，缩短 GR00T N1.7 在 LIBERO Spatial 上完成指定训练量的时间。保持输入、动作监督、更新语义和策略效果符合题目要求，交付可独立复跑的工程。

拟在新仓以 `bench/tasks/groot_libero/` 组织首题。下表列出开发分工，文件名以 Harbor 约定和本项目拟定内容区分。

| 文件或资产 | 负责人 | 具体内容 |
| --- | --- | --- |
| `instruction.md` | 模型负责人 | 题面、可修改范围、参考输入、公开自测方法、交付格式和计分规则 |
| `task.toml` | 评测维护者 | 固定题目版本、超时、交付文件和验收环境模式。资源上限以实际标定为准 |
| `environment/` | 平台开发者 | 构建训练环境，检查驱动、依赖、数据和设备可用性，准备只读参考与可写副本 |
| `checks/`（项目自定义） | 模型负责人 | 提供公开的同输入对齐、多卡归约、断点恢复样例，构建时放入开发环境 |
| `tests/test.sh` 与 `tests/verify.py` | 评测维护者 | 前者由 Harbor 调用，后者是本题的验收入口，调度独立复测并写入 `/logs/verifier/reward.json` |
| 独立端资产 | 任务方 | 隐藏轨迹、随机种子、可信基线与原始记录。与公开题目按版本绑定，不随候选工程交付 |

**发布前先验证题目本身。** 按[GR00T 验收协议](ACCEPTANCE.md)核对官方训练语义、独立 LeRobot 训练参考和 Hyper 初始配方。完整训练后，在相同初始状态下比较微调前策略、LeRobot 和 Hyper 的 LIBERO 表现。只有证明策略确实学到任务、参考可重跑，才能冻结计时基线。

**判题程序先跑正例和负例。** 正常重放应通过正确性检查，原样提交不应获得加速奖励。分别注入相机错帧、动作掩码翻转、重复样本、错误归约和漏更新。例如双卡有效动作数分别为 1 和 3，损失和分别为 2 和 12，全局均值应为 3.5。若先求局部均值再平均得到 3，判题器必须拒绝。漏判时修正检查并重新标定。

### 3.4 固定训练工作量，开放实现方式

LLaVA [数据检查](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/cfbb5ab6e65528c3f98f61202453303b67a8fb8a/tasks/llava/instruction.md#L116-L130)核对每个优化器步的全局样本及重复次数，允许样本改变所在设备和微步。具身训练同样应允许重新分卡，同时核对轨迹窗口、源帧、动作与监督范围。

| 评测方式 | Agent 的起点与权限 | 结论范围 |
| --- | --- | --- |
| Hyper 专项 | 从冻结工程副本出发，保留题面指定的 Hyper 训练路径与 FSDP2，检查实际执行路径 | 衡量框架内可获得的收益 |
| 开放重构 | 从同一工程副本出发，可保留、替换或绕过 Hyper，支持自定义算子与训练循环 | 衡量放宽权限的收益，记录最终使用的组件 |
| 从规格生成 | 只提供模型资产、任务规格及交付接口，允许自行选择技术栈 | 衡量独立生成工程的能力。另做仅提供 PyTorch 与额外提供 Hyper 的配对对照，衡量框架贡献 |

首轮先做前两组，保持设备、数据、Agent、预算与判题器一致。开放组也可以使用 Hyper，因此两组差值不能直接归因于 Hyper。

**计分规则**　固定全局有效样本和更新次数，单独核对有效动作及视频预测位置。按[验收协议](ACCEPTANCE.md)关闭性能采集，取最慢卡耗时。每组按基线、候选、基线依次实测，用两次基线平均耗时除以候选耗时，跨组取中位数。未通过质量验收或收益未超过波动范围时不宣称加速。失败和超时计入总卡时及预定运行次数。

**结果分类。** 候选违反训练要求、运行失败或没有稳定收益时，记录未达标及具体原因。若参考运行异常、设备故障或证据缺失，单列为待复测，不能当作有效的零加速测量。预定运行清单和实际资源开销均保留。

## 4 首版实施与交付

### 4.1 首批题目与演进顺序

| 题目 | 用户请求 | 独立验收重点 |
| --- | --- | --- |
| GR00T 一键微调与恢复 | 用已分配的设备完成微调，中断后从上次进度继续，给我能加载的策略 | 重复点击不重复提交，关闭对话后仍可按任务 ID 取回结果。注入一次中断，对照连续训练的样本位置、更新次数、优化器状态和导出结果。这是流程验收，单独报告 |
| GR00T 等效训练加速 | 在同样的设备和训练量下缩短训练时间，保持 LIBERO 策略效果 | 覆盖动作有效数不等与梯度累积，检查损失归约、参数更新、收敛和配对成功率。比较完整更新耗时 |
| OpenWAM-α 双相机联合训练 | 保留双视角和视频、动作联合预测，缩短指定训练任务的用时 | 核对两路源帧、时间戳、补齐位、噪声与两项损失。隐藏集覆盖高低窗口重叠率。真实读取计时，预解码回放只用于诊断 |
| 跨模型经验迁移 | 将已积累的经验用于新模型，在相同预算内达到目标 | 流程冻结后启用 Fast-WAM 和 π0.5。固定智能体、任务和领域知识，仅改变历史经验是否可用，比较达标率和首次达标卡时 |

**先验证昇腾执行环境。** 用最小双卡样例检查设备分配与回收、HCCL 初始化、超时后整组退出、文件转交和独立环境复跑。验证 Agent 不可改写判题逻辑或奖励文件。若现有运行环境无法满足隔离要求，先通过集群独立作业执行复测，保留统一题面与验收接口。

**再接入真实任务。** 完成 GR00T 恢复测试与判题标定，同步采集 OpenWAM-α 的取数和计算时间。每道题独立确定预算和容差，基线合格后才开放计分。最后在同一题上接入自研 Pipeline 与外部 Agent，检查评测能否脱离某个 Agent 和某个训练后端运行。

### 4.2 用户收到的交付件

用户在同一任务页查看进度、停止原因、已消耗卡时和验收状态。通过验收后可一键复跑、将方案用于后续训练，或下载完整工程。复跑无需再次调用智能体。

| 交付件 | 内容 | 使用方式 |
| --- | --- | --- |
| 训练工程 | 完整源码快照、最终配方、依赖锁定文件、启动入口、权重和数据版本清单 | 在干净环境恢复授权资产并重复运行。自定义算子和代码改动随工程交付 |
| 训练产物 | 完成训练时提供检查点、策略权重或模型、处理器与归一化统计，附适用范围 | 继续训练、导出或接入 LIBERO。仅做短程优化时标明检查点用途 |
| 效果报告 | 基线与候选的训练量、吞吐、峰值显存、曲线、任务效果、成本和验收结论 | 查看收益来自何处、哪些条件下有效、哪些检查尚未完成 |
| 复现记录 | 任务清单、环境、版本差异、试验记录、失败原因和回退版本 | 从指定版本重放开发试验，不包含隐藏验收数据、密钥或未授权资产 |

**没有合格候选时保留原方案。** 若候选通过质量检查但没有稳定加速，报告实测差异。若预算不足以完成验收，只交付标有“待验收”的试验快照和待补项。平台内部另行沉淀经审核的 Skill、回归用例与流程版本，不自动公开用户代码和日志。
