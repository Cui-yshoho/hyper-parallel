# 面向具身智能的 AI 原生训练系统 · 独立建仓方案

[文档首页](README.md) · [方案设计](DESIGN_NOTES.md) · [开发任务表](IMPLEMENTATION_TASKS.md) · [跨框架训练基准](TRAINING_BENCHMARK.md)

[代码目录](#layout) · [面向 Agent 的设计](#agent-ready) · [训练入口](#unified-trainer) · [双后端](#backends) · [GR00T 接入](#groot-integration) · [OpenWAM-α 接入](#openwam-integration) · [Runtime 使用条件](#model-runtime) · [策略推理与仿真](#evaluation) · [RL 对接](#rl-integration) · [训练对照](#training-benchmark) · [RSI 验收](#rsi-benchmark)

**首版交付一个能独立安装的训练包。** 先接入 GR00T N1.7 和 OpenWAM-α，共用 WorldTrainer、数据读取与检查点管理。用户按模型名选择配方，按需选用 HyperParallel 或 PyTorch 原生 FSDP2。常规训练无需启动 Agent。 首版以 GR00T 微调后的策略推理和 LIBERO 多任务评测为交付目标，OpenWAM-α 先评测动作与视频预测。后续按需对接外部强化学习框架。

**先验证通用 Coding Agent 能节省多少训练优化成本。** 团队负责定义任务、提供可复跑的训练配方、采集诊断信息并独立验收。Agent 可以修改已有实现，后续也可从任务规格生成独立工程。两种方式分别报告成本和结果。

[历史记录](reference/STATUS.md)覆盖 Hyper 分支上的四套配方。新项目已跑通四套真实配方的单卡训练、双后端更新、续训和导出重载，实际命令与限制见 [WorldTrainer 入门](../QUICKSTART.md)。GR00T 仍缺独立训练参考和有效策略基线。下文的自主生成流程与正式评测题均为设计方案。

## 1 具身训练框架

### 1.1 整体架构与仓库边界

**当前开发方式。** 训练项目暂放在 Hyper 仓库根目录的 `embodied/`，本节目录树为目标布局。模型与任务代码在子项目中演进，通用基础设施在 Hyper 独立演进。实验期间通过版本组合验证两边的修改，详见[开发边界与实验基准](../AGENTS.md)。

用户直接运行配方时，由 WorldTrainer 完成训练。需要优化时，通用 Coding Agent 在授权副本中修改和试跑。评测团队审核题目并在独立环境复测。图中的任务服务和自动交付属于后续规划。

#### 训练、自动优化与交付

```mermaid
flowchart TD
    U["AI 会话或模型页"] -->|常规训练| T["WorldTrainer"]
    C["训练配方"] --> T
    D["DataPipeline"] -->|轨迹批次| T
    T -->|调用前向| R["模型适配代码"]
    T -->|同步与分片| H["HyperParallel 或 PyTorch"]
    T --> W["续训检查点"]
    T -->|按需导出| X["模型权重与处理器"]
    X --> I["策略推理"]
    I -->|动作| L["LIBERO"]
    L -->|下一步观测| I
    L --> Q["分任务成功率"]
    X --> O["离线动作与视频误差"]
    U -->|优化或生成| P["通用 Coding Agent 与试验工具"]
    C -->|已有工程| P
    S["任务规格与授权资产"] --> P
    P -->|优化与重构| A["修改后的训练工程"]
    P -->|从规格生成| B["独立训练工程"]
    A --> J["独立 Judge"]
    B --> J
    F["冻结基线与隐藏样本"] --> J
    J --> E["复跑工程与验收报告"]
```

<a name="layout"></a>
#### 代码目录

包名暂用 `embodied`。框架维护公共训练流程，每个模型的构建、处理器、损失和导出约定集中在自己的目录。新模型先增加模型目录、配方、单步样例和测试，再在 `registry.py` 登记名称。只有本模型使用的逻辑留在该目录。

```text
embodied/
├── pyproject.toml
├── src/embodied/
│   ├── __init__.py
│   ├── train.py                  # 解析配置，组装训练对象
│   ├── config.py                 # 参数校验、默认值与完整配置导出
│   ├── trainer.py                # WorldTrainer
│   ├── checkpoint.py             # 训练状态保存与续训
│   ├── models/
│   │   ├── registry.py           # 按名称延迟导入模型
│   │   ├── groot_n17/
│   │   │   ├── AGENTS.md
│   │   │   ├── model.py          # 策略构建与动作损失
│   │   │   └── libero.py         # GR00T 观测与控制动作转换
│   │   ├── openwam_alpha/
│   │   │   ├── AGENTS.md
│   │   │   ├── model.py          # 联合前向与参数分组
│   │   │   ├── processor.py      # 双相机窗口与动作表示
│   │   │   └── checkpoint.py     # 官方权重格式适配
│   │   ├── pi05/
│   │   ├── fastwam/
│   │   ├── cosmos_predict25/
│   │   └── cosmos3/
│   ├── data/
│   │   ├── dataset.py            # LeRobot 与原生数据集
│   │   ├── trajectory.py         # 轨迹窗口与时间对齐
│   │   ├── transforms.py         # 公共图像与动作变换
│   │   └── loader.py             # 采样、组批与采样位置恢复
│   ├── distributed/
│   │   ├── hyper.py
│   │   └── torch.py
│   ├── recipes/                  # 随包提供的训练配方
│   └── evaluation/
│       ├── reload.py             # 按模型重载导出目录
│       ├── predict.py            # π0.5 与 Fast-WAM 单窗口动作预测
│       ├── errors.py             # 离线动作与视频误差
│       └── libero.py             # 公共回合执行与成功率统计
├── integrations/rlinf/           # 后续可选适配，独立于训练包
├── examples/                     # 各模型的单步样例
│   ├── groot_n17/train.py
│   ├── openwam_alpha/train.py
│   ├── pi05/train.py
│   └── fastwam/train.py
├── tests/                        # 模型、双后端与续训回归
├── rsi/                          # 独立作业与工程生成
├── benchmarks/
│   ├── training/
│   │   ├── configs/              # 跨框架实验配置
│   │   ├── adapters/             # 各实现的配置、启动命令和指标映射
│   │   ├── runner.py             # 调度独立进程与重复试验
│   │   ├── metrics.py            # 统计耗时、吞吐与显存
│   │   └── report.py             # 生成配置差异表与对照报告
│   ├── rsi/
│   │   ├── tasks/                # Harbor 题面、公开样例和环境定义
│   │   └── verifier/             # 独立复测与判题入口
│   └── common/
│       ├── environment.py        # 记录软硬件环境与实际加载版本
│       └── artifacts.py          # 保存配置、日志和产物清单
└── docs/
```

`config.py`、`eval.py`、`runtime.py` 等模型专用文件按需增加。公共 `checkpoint.py` 保存本次训练进度，模型目录中的同名文件负责上游权重格式转换。两者可以独立演进。

| 新仓模块（拟） | 维护职责 | 与其他项目的关系 |
| --- | --- | --- |
| `train.py`、`trainer.py`、`checkpoint.py` | 构建训练对象，调度反向和更新，保存与恢复训练状态 | 参考 Hyper 已有实现，训练包自行维护公共接口 |
| `models/` | 按模型维护权重映射、原生前向、损失、处理器和策略推理 | 优先接入发布方实现，登记可复跑的版本与资产来源 |
| `data/` | DataPipeline 读取轨迹、对齐多路观测与动作、组织批次并恢复采样位置 | 复用 LeRobot 和模型原生处理器，支持按窗口回放 |
| `evaluation/` | 重载导出模型，计算动作与视频误差，运行 LIBERO 闭环 | 训练用户可以独立调用。正式成绩由评测端复测后写入 |
| `integrations/rlinf/`（规划） | 将模型的批量采样和训练前向接入 RLinf | 环境交互、轨迹收集与强化学习更新交给外部框架，常规训练无需安装 RLinf |
| `rsi/`（规划） | 提供预算记录、试验归档与工程导出工具 | 通用 Agent 组织试验，按需调用 HyperInfraRSI 工具 |
| `benchmarks/` | `training/` 对照不同训练实现，`rsi/` 验收 Agent 交付的工程 | `common/` 复用环境记录和产物归档代码。隐藏样本、冻结参考和成绩写权限由独立评测端保管 |
| `distributed/` | 按配置选择一种后端，管理设备网格、分片、梯度同步、裁剪和分布式存储 | 按需导入，原生 PyTorch 路径可在未安装 Hyper 的环境中运行 |

新仓独立发布安装包、兼容矩阵、模型文档与贡献指南，统一接收模型适配和性能问题。通用分片、通信和数据调度能力继续在 HyperParallel 维护。

**代码归属。** 官方模型仓维护网络实现，具身仓维护模型接入、训练语义、数据和评测。已有 Hyper 具身分支保留为对照。新仓直接调用通用分布式接口，逐项核对既有训练结果，避免复制 Hyper 整套配置系统。

**发布与评测分开推进。** 首版同步建设跨框架训练基准，准备 GR00T 公开样例和判题程序。独立训练参考与策略质量门槛标定后，再开展正式 RSI 评测。框架发布无需等待 RSI 搜索和生成能力完成，详见[实施顺序](#release-plan)。

<a name="unified-trainer"></a>
### 1.2 WorldTrainer 与训练入口

**每个训练作业只有一个更新循环。** `train.py` 负责组装模型、数据和后端，`WorldTrainer` 负责推进训练。模型按自己的任务定义返回可反向的损失和日志指标。新增模型时，训练循环无需增加按模型名称判断的分支。

```mermaid
flowchart TD
    Y["训练配方"] --> E["train.py"]
    E -->|按模型名加载| M["models/registry.py"]
    E -->|按后端名加载| B["distributed/"]
    M -->|模型专用处理器| D["data/loader.py"]
    M -->|构建与冻结| F["GR00T 或 OpenWAM-α"]
    B --> H["hyper.py"]
    B --> P["torch.py"]
    H --> S["分片后的模型"]
    P --> S
    F --> S
    D -->|轨迹批次| T["WorldTrainer"]
    S -->|前向与损失| T
    T -->|保存进度| C["checkpoint.py"]
    T -->|训练完成| K["train.py 按需调用 checkpoint.export"]
    K -->|Recipe.export| V["export/"]
    V -->|独立进程| Z["evaluation/reload.py"]
```

[训练入口](../src/embodied/train.py)按名称加载一个模型配方和一个后端。[WorldTrainer](../src/embodied/trainer.py)创建采样窗口，先对模型分片，再用配方构建优化器。以下摘录省略了资产检查、随机种子和日志。

```python
with init_backend(cfg["distributed"]) as backend:
    recipe = get_model(cfg["model"])(cfg, backend.device)
    trainer = WorldTrainer(cfg, recipe, backend)
    trainer.fit(resume)
    if cfg["training"]["export"]:
        export(recipe, backend, trainer.model, output, trainer.step)
```

模型注册表只保存名称和对应的包路径，选中模型后才加载依赖。YAML 描述模型、数据和训练参数，不再嵌套 `_target_` 或方法调用列表，Python 明确写出构建顺序。完整解析配置随训练结果保存，包括默认值、模型版本、数据版本和后端。

#### 一次更新的职责划分

| 模块 | 负责的工作 | 一次更新交付什么 |
| --- | --- | --- |
| `WorldTrainer` 训练调度 | 确定累积窗口，调度反向、同步、裁剪和参数更新，记录指标并触发保存 | 完成的更新步数、训练指标与恢复位置 |
| 模型适配代码 | 加载上游模型，声明冻结范围、参数组和分片边界，实现原生前向与损失 | 可反向的损失、归约约定、有效计数与分项指标 |
| `DataPipeline` 数据供给 | 读取轨迹、对齐多路观测和动作，按采样计划组批 | 带样本索引、时间位置和有效掩码的批次 |
| 分布式后端 | 初始化进程组，包装模型，执行同步和全局裁剪，读写分片状态 | 已包装模型、梯度归约约定与后端状态 |

<a name="model-runtime"></a>

#### Runtime 的使用条件

**先用模型自己的 `forward` 表达固定计算顺序。** 只有运行时需要协调多个模块的设备、通信或跨步状态，且普通模型函数难以独立完成时，才在该模型下增加 `runtime.py`。

| 具体情况 | 实现位置 | 是否增加 Runtime |
| --- | --- | --- |
| GR00T 的视觉语言主干和动作头随一次策略调用完成计算 | `groot_n17/model.py` 封装策略前向和动作监督 | 无需增加 |
| OpenWAM-α 每步按固定顺序编码、卸载冻结模块，再联合预测 | `openwam_alpha/model.py` 调用原生接口，用局部函数管理条件编码 | 无需增加 |
| 冻结编码器需要跨微批预取、异步卸载，并在恢复时重建缓存 | 模型自己的 `runtime.py` 持有缓冲区、事件和清理逻辑 | 有该需求时增加 |
| 视频和动作分支分属不同设备组，需要协调特征传输与梯度回传 | 模型 Runtime 管理调用次序，后端负责通信原语 | 有该需求时增加 |

模型适配代码可以在内部调用 Runtime，对训练循环仍暴露相同的前向和状态接口。多个模型出现相同需求并验证可共用后，再提取公共实现。

#### 从 LLM、DiT 到具身联合训练

| Hyper 现有训练路径 | 一次更新如何执行 | 模型管理的重点 |
| --- | --- | --- |
| [LLM · TextTrainer](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/trainer/text_trainer.py#L242-L305) | 统计有效监督 token，调用公共前反向与参数更新逻辑 | 常规语言建模可把主干作为一个训练单元，内部仍可使用张量并行或专家并行 |
| [DiT · DiTTrainer](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/trainer/dit_trainer.py#L284-L308) | 在线条件编码在无梯度环境中执行，随后训练去噪模型 | [条件模型](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/trainer/dit_trainer.py#L163-L183)与可训练主干分开管理，冻结编码器可单独卸载 |
| [WAM · OpenWAM-α](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/openwam_alpha/recipes/libero.yaml#L25-L56) | 先复用 DiT 的条件编码，再由视频与动作分支联合前向，按原生总损失更新 | 同时管理冻结编码器和参与联合反向的分支。现用根模块分片，分支独立分片仍待扩展 |

**以解冻 VAE 为例。** 现有[条件编码组件](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/components/modules/condition.py#L36-L65)要求编码器已冻结。若后续配方要微调 VAE，只改 `requires_grad` 会触发检查。即使绕过检查，沿用无梯度编码也无法更新 VAE。

- `DataPipeline` 改为提供原始帧，停用旧 VAE 生成的特征缓存。
- 模型适配代码将 VAE 纳入可求导的前向，调整冻结范围、参数组与分片声明。
- `WorldTrainer` 在各分支同步更新时沿用原有累积和更新流程。若改为交替更新，再调整调度。

**Cosmos Framework 将训练目标与更新调度分开。** [MoT 训练步骤](https://github.com/NVIDIA/cosmos-framework/blob/b52271d822c7559a255a7874011e6a2e115735fc/cosmos_framework/trainer/pipelines/mot/executor.py#L2286-L2305)包含按模态编码、采样噪声、拼接序列和计算流匹配损失。[Trainer](https://github.com/NVIDIA/cosmos-framework/blob/b52271d822c7559a255a7874011e6a2e115735fc/cosmos_framework/trainer/trainer.py#L1382-L1409)负责调用训练步骤并触发反向。新仓沿用这一分工，通过已分片模型调用 `forward` 或原生损失封装，新增配方无需额外实现一套训练步骤类。

#### OpenWAM-α 的一次参数更新

```mermaid
sequenceDiagram
    participant D as DataPipeline
    participant T as WorldTrainer
    participant R as OpenWAM 适配模型
    participant B as 分布式后端
    Note over T,B: 进入循环前已完成加载、冻结与分片
    T->>D: 按采样计划准备累积窗口
    loop 窗口内的每个微批
        D-->>T: 双相机画面、状态、动作和掩码
        T->>R: 调用已分片模型的前向
        R->>R: 在线编码并调用原生联合训练目标
        R-->>T: 总损失、分项指标与归约信息
        T->>T: 按累积规则触发反向
    end
    T->>B: 完成梯度同步并全局裁剪
    T->>T: 更新参数和学习率
    T->>D: 确认已消费的样本位置
    opt 到达保存步
        T->>B: 写入模型与优化器分片
        T->>T: 记录步数与调度器状态
        T->>D: 保存采样位置与随机状态
    end
```

[OpenWAM-α 配方](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/openwam_alpha/recipes/libero.yaml#L25-L50)把视频和动作权重传给原生模型。[前向封装](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/components/modules/objective.py#L46-L61)在分片边界内调用 `compute_loss`，返回可反向的总损失。视频与动作分项已经 `detach()`，只用于日志。模型保留原生计算，WorldTrainer 按累积规则缩放总损失，避免重复加权。

GR00T 的有效动作数可能因卡而异。对需要全局均值的目标，DataPipeline 提供有效掩码，模型适配代码按目标定义提供计数。WorldTrainer 在反向前取得整个累积窗口的全局计数，结合后端梯度归约方式缩放。已按原生语义归约的目标不再重复归一化。

**中断恢复**　WorldTrainer 在更新边界保存步数和随机状态，并关联同一步的模型与采样状态。DataPipeline 按已消费的位置恢复，丢弃尚未消费的预取结果，避免跳过样本。恢复后对照连续训练的下一批样本、损失与参数更新。

<a name="cosmos3-runtime"></a>
#### VeOmni 的 Cosmos3-Nano 模块管理

**对外是一个模型，对内按模块管理训练状态。** 以 VeOmni [DROID 默认 WAM 配方](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/configs/seed_omni/Cosmos3/cosmos3_nano/action/train/droid.yaml#L12-L45)为例，五个模块共同完成一次前向，只有三个模块包含可训练参数。[训练器](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/veomni/trainer/omni/omni_trainer.py#L598-L625)拿到一个总损失，按微批统一反向，在累积窗口结束时更新参数。

[模块配置](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/configs/seed_omni/Cosmos3/cosmos3_nano/action/train/modules_train.yaml)决定加载哪些组件和启用哪些选项，[训练图](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/configs/seed_omni/Cosmos3/cosmos3_nano/action/train/graph_train.yaml)决定调用顺序。同一个模块可以出现在多个计算节点，例如动作模块在 MoT 前编码，在 MoT 后解码。

```mermaid
flowchart TD
    T["文本编码器 · 冻结"] --> M["MoT · 训练生成侧"]
    V["VAE · 冻结"] --> F["Flow Connector · 视频输入"]
    F --> A["Action · 动作输入"]
    A --> M
    M --> FD["Flow Connector · 视频解码"]
    M --> AD["Action · 动作解码"]
    FD --> VL["视频损失"]
    AD --> AL["动作损失"]
    VL --> L["联合损失"]
    AL --> L
```

*图中展示默认 WAM 训练图的调用依赖。重复出现的 Flow Connector 和 Action 各自共享一套参数。*

| 模块 | 默认训练范围 | Runtime 需要管理的状态 |
| --- | --- | --- |
| [文本编码器](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/veomni/models/seed_omni/modules/cosmos3/text_encoder/modeling.py#L30-L33)、[VAE](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/veomni/models/seed_omni/modules/cosmos3/vae/modeling.py#L99-L100) | 两者冻结，仍参与在线前向 | 加载权重、配置设备和精度，跳过优化器与训练检查点管理器 |
| [MoT 主干](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/veomni/models/seed_omni/modules/cosmos3/mot/modeling.py#L813-L828) | 默认训练生成侧，按参数名选择可训练参数 | 在模块内区分冻结与可训练参数，分片后校验参数归属 |
| [Flow Connector](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/veomni/models/seed_omni/modules/cosmos3/flow_connector/modeling.py#L648-L682)、[Action](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/veomni/models/seed_omni/modules/cosmos3/action/modeling.py#L137-L162) | 两者参与训练，分别产生视频和动作损失 | 同一模块的多次调用共用一份参数与优化器状态，避免重复更新 |

##### 从模块构建到参数更新

1. **逐模块构建。** [构建函数](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/veomni/models/seed_omni/omni_model_runtime.py#L725-L762)按模块名创建 `OmniModuleRuntime`。单模块对象按模型声明执行冻结和并行包装，为[有可训练参数的模块](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/veomni/models/seed_omni/omni_module_runtime.py#L616-L647)构建优化器和调度器。`OmniModelRuntime` 保留名称到模块对象的映射，并向训练器提供统一入口。
2. **按配置选择分片边界。** DROID 配方指定 FSDP2、`ulysses_size: 1`，未覆盖 [`fsdp_scope` 默认值](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/veomni/arguments/arguments_types.py#L828-L842)，因此按模块包装。切换到 `model` 时，[子模块跳过独立包装](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/veomni/models/seed_omni/omni_module_runtime.py#L475-L491)，由[组合模型统一建立分片树](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/veomni/models/seed_omni/omni_model_runtime.py#L275-L289)。按模块包装不代表模块各占一组卡，这份配方没有展示跨设备组流水线。
3. **统一前向和更新。** [组合运行时](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/veomni/models/seed_omni/omni_model_runtime.py#L473-L505)通过 `self.model(...)` 进入前向，保留 FSDP 钩子。它通过[模块上下文](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/veomni/models/seed_omni/omni_model_runtime.py#L445-L448)选择节点对应的并行状态，[模型本身](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/veomni/models/seed_omni/modeling_omni.py#L498-L540)遍历训练图并收集损失。[OmniTrainer](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/veomni/trainer/omni/omni_trainer.py#L530-L552)对缩放后的总损失反向。DROID 设定[全局裁剪](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/configs/seed_omni/Cosmos3/cosmos3_nano/action/train/droid.yaml#L24-L35)，各可训练模块使用[同一个裁剪系数](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/veomni/distributed/clip_grad_norm.py#L213-L230)，随后通过[聚合优化器](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/veomni/models/seed_omni/omni_model_runtime.py#L247-L273)统一步进。
4. **按模块恢复。** [组合运行时](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/veomni/models/seed_omni/omni_model_runtime.py#L649-L657)逐个调用模块的保存和加载方法。[完全冻结的模块](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/veomni/models/seed_omni/omni_module_runtime.py#L694-L737)跳过训练检查点管理器。若这些模块还有影响续训的随机状态或缓存，需另行保存，不能仅凭参数冻结就忽略状态。

#### Hyper 可复用组件与首版接入范围

<a name="backends"></a>
##### HyperParallel 与 PyTorch 双后端

首版计划支持单卡与两种 FSDP2 实现。配方设置 `distributed.backend: hyper` 或 `distributed.backend: torch`，分片策略均为 `fsdp2`。后端名指定分布式实现，设备类型另行配置。一次作业只初始化选中的后端。

| 操作 | HyperParallel | PyTorch |
| --- | --- | --- |
| 建立设备网格 | [顶层导出的 init_device_mesh](https://github.com/mindspore-ai/hyper-parallel/blob/35c6c0e48135d364d63b357c4c331e1ea1a37dc7/hyper_parallel/__init__.py#L18-L38) | `torch.distributed.device_mesh.init_device_mesh` |
| 模型分片 | [fully_shard](https://github.com/mindspore-ai/hyper-parallel/blob/35c6c0e48135d364d63b357c4c331e1ea1a37dc7/hyper_parallel/core/fully_shard/api.py#L726-L742) | `torch.distributed.fsdp.fully_shard` |
| 分布式保存与加载 | [distributed_checkpoint](https://github.com/mindspore-ai/hyper-parallel/blob/35c6c0e48135d364d63b357c4c331e1ea1a37dc7/hyper_parallel/core/distributed_checkpoint/__init__.py#L21-L35) | `torch.distributed.checkpoint` |

各后端分别管理 Mesh、DTensor、混合精度和分片存储。先验证同一后端的中断续训。跨后端对照使用相同初始权重与样本计划，按逻辑参数名比较更新，暂不承诺直接互读训练中的分片检查点。

**区分上游接口和具身分支实现。** [Hyper 上游训练循环](https://github.com/mindspore-ai/hyper-parallel/blob/35c6c0e48135d364d63b357c4c331e1ea1a37dc7/hyper_parallel/trainer/base.py#L1404-L1469)包含按有效 token 数归约的路径。下表链接固定到旧具身分支的实现，供新仓对照训练语义。首版保留两套模型的根模块分片边界，由各后端实现包装，避免直接依赖 Hyper 内部的 `_builder`。

| 环节 | 具身分支参考实现 | 新仓需要补齐 |
| --- | --- | --- |
| 模型初始化 | [materialize_model](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/embodied.py#L216-L256) 串联构建、权重加载、初始化和前向适配 | 记录模块名、对象引用、权重来源、冻结范围和设备。共享参数只登记一个更新归属 |
| 冻结条件编码 | [EncodedCondition](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/components/modules/condition.py#L33-L65) 可复用冻结编码器并按需卸载 | 将在线编码与离线特征配置互斥。可训练编码器需走有梯度的前向 |
| 分片与设备 | [FSDP2Manager](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/distributed/_builder/fsdp_adapter.py#L801-L852) 已支持根模块或指定子模块包装 | 保留现有根分片。分支拆分后核对实际调用是否触发参数收集。[当前原生入口](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/embodied.py#L310-L331)仍限制网格，独立设备组需另行扩展 |
| 前向与损失 | [原生训练目标封装](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/components/modules/objective.py#L46-L61) 已保留可反向总损失与独立日志项 | 统一返回有效计数及归约约定。针对 Cosmos3 明确两项损失由谁合并，避免在训练器里再次加权 |
| 优化器与调度器 | [ModelOptimizer](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/components/optim/builders.py#L42-L67) 接入模型原生参数组。[ChainedOptimizer](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/core/optimizer/optimizer.py#L47-L78) 与 [MultiLRScheduler](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/components/optim/lr_scheduler.py#L28-L51) 已支持组合管理 | 仅在模块需要不同优化器时拆分，核对可训练参数无遗漏、无重复。不同更新频率交给 WorldTrainer 调度 |
| 梯度裁剪 | [BaseTrainer](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/trainer/base.py#L1061-L1077) 已有模型级梯度裁剪 | 同一模型先复用全局裁剪。拆成多组后验证共享参数去重和跨组范数，避免分别裁剪改变更新方向 |
| 断点恢复 | [检查点回调](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/trainer/callbacks/checkpoint_callback.py#L312-L350) 已记录数据迭代和随机状态，[已有双卡恢复记录](reference/STATUS.md) | 首版沿用整模型检查点，补冻结权重版本和模块映射。独立保存模块时校验所有分片、优化器和数据进度属于同一更新步 |

**首版验证重点**　固定 OpenWAM-α 同一批数据和随机状态，核对冻结参数无更新、每个可训练参数只归属一个优化器、视频与动作指标分别可见、联合梯度与原始配方一致。中断恢复后再比较下一批样本和参数更新。只有原生前向无法表达所需的跨模块调度时，再引入可配置训练图。

**首批模型接入顺序**　现有 [VLMTrainer](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/trainer/vlm_trainer.py#L51-L91)串联模型构建、数据加载和优化器初始化，[训练循环](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/trainer/vlm_trainer.py#L264-L324)已统一处理微批和更新。OpenWAM-α 同时参考 [DiTTrainer 的条件编码与反向流程](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/trainer/dit_trainer.py#L284-L308)。新仓按以下顺序接入。

1. 固定 GR00T 和 OpenWAM-α 的输入、随机状态和单步参考结果，保留原配方作为回归入口。
2. 将轨迹采样、预处理和组批放入 `data/`，对齐每步源帧、动作和掩码。将[模型构建](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/embodied.py#L295-L331)和原生前向放在模型目录，按声明交给后端分片，对齐损失和梯度。
3. 由 WorldTrainer 接管更新循环，复测双卡累积和中断续训。同一作业仅保留一个负责反向和更新的循环。

<a name="data-pipeline"></a>
### 1.3 DataPipeline · 轨迹读取、预处理与组批

**首版要求同一窗口能被准确回放。** GR00T 需要对齐观测、状态、动作及补齐位。OpenWAM-α 还需知道两路相机各自读取了哪些源帧。DataPipeline 是从读取到组批的数据流程，由 `data/` 中的函数和 DataLoader 组成。读取时保存轨迹标识、窗口起点、相机时间范围和动作区间，调用模型原生处理器后按固定窗口数量组批。

**数据与模型的边界**　在线 VAE 编码使用模型权重和设备，由模型前向调用。若配方允许离线编码，DataPipeline 负责索引和读取已有特征，核对编码器版本、预处理配置和源帧。在线增强会改变输入或编码器参与训练时，保留在线编码。两条路径只执行一次编码。

#### VeOmni 的 DROID 样本构造流程

**同一条 DROID 轨迹，训练目标决定了哪些窗口可用、如何构造动作。** VeOmni 在[转换阶段](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/scripts/seed_omni/data/convert_cosmos3_droid.py#L155-L173)逐帧滑动，每个完整窗口写一行 Parquet。动作和状态已按窗口截取，视频只记录原文件位置与时间范围。训练时可以按窗口打乱和分片，无需预先切出大量短视频。

| [DROID 配方](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/configs/seed_omni/Cosmos3/cosmos3_nano/action/train/droid.yaml#L1-L11) | [轨迹来源](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/scripts/seed_omni/data/convert_cosmos3_droid.py#L222-L232) | [动作处理](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/veomni/models/seed_omni/modules/cosmos3/action/processing.py#L60-L102) |
| --- | --- | --- |
| WAM | 成功轨迹，33 帧 | 初始状态占一行，后接 32 步关节与夹爪指令。共占 33 个动作侧 token，预测步数为 32 |
| 前向动力学 | 成功和失败轨迹，17 帧 | 相邻末端位姿求差得到 16 步动作，配合夹爪指令作为视频预测条件 |

**在线读取与组批。** [DROID 适配器](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/veomni/data/seed_omni/preprocess/cosmos3_droid.py#L26-L100)将窗口起点换算为三路相机各自的读取时间，已截取的动作不再偏移。[数据变换](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/veomni/data/seed_omni/seedomni_transform.py#L235-L253)读取媒体，再调用各模块的 CPU 处理器。[视频处理器](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/veomni/models/seed_omni/modules/cosmos3/vae/processing.py#L109-L157)将腕部画面放在上方，两路外部画面缩小后并排放在下方，按视频形状估算 token 数。动作处理器转换夹爪开合方向、补齐维度并记录实际宽度。[默认配方](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/configs/seed_omni/Cosmos3/cosmos3_nano/action/train/droid.yaml#L55-L87)开启动态组批，微批预算为 45,056 token。[整理函数](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/veomni/data/seed_omni/collator.py#L101-L124)检查字段一致性，保留每个样本的多模态列表。在线 VAE 编码仍由模型执行。

#### 新仓的读取与恢复流程

同一条轨迹可按任务建立不同的窗口索引。LeRobot 按字段偏移取数，已有原生索引的数据集可以直接接入。保留原始视频和各模型的输入格式，无需统一转存 Parquet。

| 环节 | Hyper 可复用范围 | 新仓需要补齐 |
| --- | --- | --- |
| 索引与读取 | 参考 [LeRobot 入口](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/data/embodied/dataset.py#L31-L94)，支持轨迹筛选、字段偏移和视频后端 | 直接调用 LeRobot，按任务筛选有效窗口，记录轨迹、起点、相机时间范围及动作区间。明确尾部丢弃或补齐规则 |
| 多视角与动作 | 复用[原生处理器调用方式](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/data/embodied/processor.py#L124-L141)与[画面组合逻辑](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/data/embodied/trajectory.py#L169-L215)。现有两条路径均有取首路相机掩码的逻辑 | 逐路校验时间和缺帧，按模型拼图、转换动作坐标和夹爪方向。分别保留有效掩码与监督范围 |
| 组批与恢复 | 参考 [FixedBatchDataLoader](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/data/batching/build_dataloader.py#L404-L486) 和自定义整理函数入口 | 保存批内窗口标识和已消费位置。恢复后逐项比对下一批源帧、动作与掩码 |

#### 后续可复用的调度组件

相邻的两个 33 帧窗口在步长为 1 时重叠 32 帧。打乱后是否仍会重复解码、是否拖慢训练，要看实际读取顺序和最慢卡的等待时间。以下能力保留为技术参考，待具体模型的实测结果确认瓶颈后再立项。

| 待确认的瓶颈 | Hyper 可复用组件 | 可尝试的改动 |
| --- | --- | --- |
| 同一批中各卡计算耗时差异大 | 对接[成本回调](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/distributed_data/cost_model.py#L249-L290)、[贪心分配](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/distributed_data/balancing_algorithm.py#L221-L292)与[元数据模式直读](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/distributed_data/native_source.py#L344-L365) | 解码前从窗口索引估算成本。用 token 预算控制容量，另估算主干、VAE 和未被预取掩盖的解码等待。只在可合批窗口间调度 |
| 重复解码或传输导致设备等待 | 对接[独立数据进程](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/distributed_data/process_data.py#L182-L242)与[异步设备传输](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/distributed_data/device_prefetch.py#L178-L218) | 按源视频和帧号复用解码结果，随机增强按窗口独立执行。异步传输前确认批次中的图像已转为张量 |

<a name="models"></a>
### 1.4 Models · 六套模型配方

每套配方登记上游版本、权重来源、数据字段、原生训练目标和导出格式。模型适配代码负责把批次转换为原生输入，并返回可反向的损失、有效监督计数和分项指标。新增模型沿用公共训练循环。

| 训练任务 | 模型与上游入口 | Hyper 现状 | 新仓接入工作 |
| --- | --- | --- | --- |
| VLA | [GR00T N1.7](https://github.com/NVIDIA/Isaac-GR00T) | [LIBERO Spatial 配方](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/groot_n17/recipes/libero_spatial.yaml)已验证单步更新与双卡续训 | 完成微调，导出含动作归一化配置的策略并重载，运行多任务闭环 |
| VLA | [π0.5](https://github.com/Physical-Intelligence/openpi) | [现有配方](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/pi05/recipes/libero_spatial.yaml)有[双卡恢复对照](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/scripts/verify_pi05_resume.py) | 训练、续训、导出和离线预测已接入，待补多任务策略评测 |
| WM | [Cosmos-Predict2.5](https://github.com/nvidia-cosmos/cosmos-predict2.5/blob/main/docs/post-training_video2world_action.md) | 待接入 | 复跑 Bridge 的 13 帧样例。首帧和 12 步已知动作作为条件，只计算视频去噪损失 |
| WAM | [OpenWAM-α](https://github.com/OpenWAM-Official/OpenWAM) | [双相机配方](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/openwam_alpha/recipes/libero.yaml)已做 CPU 缩小模型对照 | 用完整权重多卡训练，逐项核对源帧、视频与动作损失及参数更新 |
| WAM | [Fast-WAM](https://github.com/yuantianyuan01/FastWAM) | [缩小模型更新](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/fastwam/recipes/libero_spatial.yaml)和官方 VAE 编码已分别验证 | 已用真实视频和完整权重验证在线 VAE、联合训练与动作预测 |
| WAM | [Cosmos3-Nano](https://github.com/NVIDIA/cosmos-framework/blob/main/docs/action_policy_droid_posttrain.md) | 待接入 | 复跑 DROID 策略训练，转换 DCP 权重，核对三路相机、初始状态和 32 步动作 |

首批接入 GR00T 和 OpenWAM-α。Cosmos 系列先接 Bridge，再接 DROID。π0.5 可用于展示跨框架配置。π0.5 和 Fast-WAM 仍留作 RSI 迁移评测，流程冻结前不将两者的试验记录用于 Agent 调优。

<a name="groot-integration"></a>
#### GR00T N1.7 · 从 LIBERO 观测到动作监督

以下两份 YAML 均为新仓的配置设计示例，省略训练步数等配方默认项。用户只需指定模型、资产和训练选项。实际 Python 函数、返回值下标和初始化调用顺序在模型目录维护。

```yaml
model: groot_n17
pretrained: /models/GR00T-N1.7-3B
model_args:
  embodiment_tag: libero_sim
  processor_path: /models/Cosmos-Reason2-2B-processor
data:
  format: lerobot
  path: /data/libero_spatial
distributed:
  backend: hyper
  strategy: fsdp2
output_dir: outputs/groot_n17
```

1. **读取轨迹。** [GR00T 配方](../src/embodied/models/groot_n17/model.py)将策略配置传给 LeRobot 构建数据集，使用数据集元信息和统计量初始化处理器。`Recipe.batch` 组批后按 `action_mask` 统计有效动作坐标。
2. **构建模型。** `groot_n17/model.py` 使用[基础权重与数据集元信息](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/groot_n17/recipes/libero_spatial.yaml#L1-L32)构建策略。现有策略内部直接调用子模型的 `forward`，首版在最外层包装 FSDP2，训练时经 `model(batch)` 触发分片钩子。
3. **训练与交付。** 模型返回动作损失和有效元素数。若题目要求全局均值，先汇总各卡和累积窗口的有效计数，再按后端梯度归约方式缩放。导出策略、处理器和归一化配置，在独立进程重载后运行 LIBERO。

<a name="openwam-integration"></a>
#### OpenWAM-α · 从双相机轨迹到联合预测

```yaml
model: openwam_alpha
pretrained: /models/OpenWAM-Alpha
model_args:
  video_weight: 1.0
  action_weight: 1.0
data:
  format: lerobot
  path: /data/OpenWAM-LIBERO
distributed:
  backend: torch
  strategy: fsdp2
output_dir: outputs/openwam_alpha
```

1. **读取轨迹。** `openwam_alpha/processor.py` 按[双相机配方](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/openwam_alpha/recipes/libero.yaml#L63-L90)保留两路画面的时序，按步长 4 取 9 帧，配对 32 步动作。相机布局、动作表示、夹爪方向和归一化统计随配方保存。
2. **构建模型。** [上游构建函数](https://github.com/OpenWAM-Official/OpenWAM/blob/74457862cd39f4f0147e99eced627931a5617ed1/openwam/train/utils/ckpt_model_loader.py#L216-L290)返回三个对象。把[现有 YAML](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/openwam_alpha/recipes/libero.yaml#L10-L36)中的 `model_path: "1"` 和 `config_path: "2.model"` 改为显式解包。沿用先建网络、再恢复权重的顺序。以下为模型适配片段，恢复权重后还要设置设备与精度、冻结指定模块并初始化训练调度器。

```python
# models/openwam_alpha/model.py
from openwam.train.utils.ckpt_model_loader import build_architecture_from_ckpt_dir
from openwam.train.utils.checkpointing import find_latest_weights

_, architecture, checkpoint_cfg = build_architecture_from_ckpt_dir(
    ckpt_dir=cfg.pretrained, weights_required=False
)
model_cfg = checkpoint_cfg.model
weights = find_latest_weights(run_dir=cfg.pretrained)
architecture.load_checkpoint(str(weights), strict=True)
```

3. **联合更新。** 在外层模型内调用原生条件编码与 `compute_loss`，只对加权总损失反向。冻结编码器按固定次序使用和卸载，视频与动作分支共用一次更新。若后续需要跨微批异步调度，再按[Runtime 使用条件](#model-runtime)增加局部实现。
4. **复测。** 用相同窗口、噪声和权重比较两套后端的分项指标与参数更新。GR00T 示例选用 Hyper、OpenWAM-α 示例选用 Torch，两套模型均计划在两个后端验证。

#### 新模型接入时的职责划分

| 需求 | DataPipeline | 模型适配代码 | WorldTrainer |
| --- | --- | --- | --- |
| GR00T 动作微调 | 对齐观测、动作区间与补齐位 | 调用策略模型，返回动作损失和有效计数 | 按有效动作量归约 |
| Cosmos-Predict2.5 动作条件视频预测 | 提供首帧、目标帧与已知动作 | 接入官方视频编码、采样和去噪目标，动作只作条件 | 沿用累积与更新流程 |
| OpenWAM-α 联合训练 | 提供双相机窗口与动作序列 | 调用原生联合前向，保留视频与动作指标 | 用总损失反向，分项记录 |

<a name="evaluation"></a>
### 1.5 策略推理与仿真评测

**首版以 GR00T 在 LIBERO Spatial 上完成多任务评测为目标。** [四套配方已完成导出和独立进程重载](../QUICKSTART.md)。重载检查权重和配置能否恢复，离线预测检查输出误差，仿真评测检查策略能否根据新观测持续调整动作并完成任务。

#### 从训练导出到策略推理

启用 `--export` 后，[checkpoint.export](../src/embodied/checkpoint.py) 调用模型的 `Recipe.export` 写入 `export/`。评测进程通过 [reload_model](../src/embodied/evaluation/reload.py) 恢复原生模型并切换到评测模式。续训使用另存的训练检查点。仿真依赖仅在运行闭环时加载。

| 模型 | 当前代码 | 下一步 |
| --- | --- | --- |
| GR00T N1.7 | [模型配方](../src/embodied/models/groot_n17/model.py)导出权重、配置与前后处理器。当前重载仍需原始模型和处理器路径 | 固定同一条观测与指令，对比导出前后的动作，核对双相机顺序、相对动作基准、反归一化和夹爪方向 |
| OpenWAM-α | [模型配方](../src/embodied/models/openwam_alpha/model.py)导出权重、配置、分词器、转换规则和归一化统计。当前可重载网络 | 先接通离线动作与视频预测。具备从当前观测生成控制动作的路径后，再适配仿真回合 |
| π0.5 | [模型配方](../src/embodied/models/pi05/model.py)导出权重和前后处理器。重载需要原分词器路径，已验证 50 步动作预测 | 用同一组初始状态复测 LIBERO 多任务闭环 |
| Fast-WAM | [模型配方](../src/embodied/models/fastwam/model.py)导出专家、状态投影、配置与统计。重载需要 Wan 编码器，已验证 32 步动作预测 | 扩展到多条轨迹，核对不同任务的动作误差 |

[单窗口预测入口](../src/embodied/evaluation/predict.py)支持 π0.5 和 Fast-WAM，复跑命令见[入门指南](../QUICKSTART.md)。离线评测复用 [errors.py](../src/embodied/evaluation/errors.py)。动作还原到物理量纲，排除补齐步和无效坐标，按维度统计平均绝对误差。视频固定条件帧、随机种子与预测区间，在像素空间逐帧统计误差，掩码排除条件帧。两项均报告有效计数。

#### GR00T 在 LIBERO 中的单回合执行流程

```mermaid
sequenceDiagram
    participant E as 评测程序
    participant P as GR00T 策略
    participant L as LIBERO 环境
    E->>P: reset 清空动作队列和处理器状态
    E->>L: 按任务和种子重置环境
    L-->>E: 初始观测
    loop 直到成功、终止、截断或达到步数上限
        E->>P: 当前观测和任务指令
        P-->>E: 一步控制动作
        E->>L: 检查七维动作后执行
        L-->>E: 新观测、奖励和任务状态
    end
    E->>E: 记录回合结果并按任务汇总
```

[模型适配器](../src/embodied/models/groot_n17/libero.py)负责把主相机、腕部相机、机器人状态和指令转换为模型输入，调用 `select_action`，再将输出转换为环境动作。[公共评测程序](../src/embodied/evaluation/libero.py)只要求策略提供 `reset`、`act` 和 `close`。七维动作是 LIBERO 控制器的约定。当前命令行入口加载 GR00T，其他策略可实现同一接口后调用 `evaluate_libero`。

**成功率按任务统计。** 固定任务列表、初始状态、种子、仿真预热步数和回合上限，配对比较微调前后的策略。以 `info["is_success"]` 判定成功，报告成功回合数、总回合数、成功率和 95% 置信区间。达到步数上限仍未成功的回合计入分母。另需保存初始状态标识和结束原因，执行异常单列，回合缺失时标记结果不完整。

[旧分支的试跑](reference/STATUS.md)仅供追溯。新项目尚缺多任务结果。日常评测使用公开任务，正式 RSI 验收由独立 Judge 在隐藏任务上重新执行。仿真耗时与训练吞吐分开报告。

<a name="rl-integration"></a>
#### 强化学习扩展 · 先对接 RLinf

首版聚焦 PT、SFT 和策略评测。GR00T 闭环稳定后，优先评估 [RLinf 的策略接口](https://rlinf.readthedocs.io/zh-cn/latest/rst_source/reference/api/models.html)。适配代码放在可选的 `integrations/rlinf/`，保留 WorldTrainer 现有训练循环。

1. **先复现策略行为。** 从同一份 SFT 导出目录加载权重和处理器，按 `BasePolicy.predict_action_batch` 接入批量观测。固定采样条件，逐环境对照单回合策略的动作顺序、执行步数和重置行为。
2. **再对接策略更新。** 现有 `act` 只返回控制动作。结合所选算法实现 `forward` 和 `default_forward`，核对采样时需保留的模型输入、动作和策略版本。若算法依赖动作对数概率或价值估计，先确认模型能够提供相应输出并复算，再启用更新。
3. **复用同一套评测。** 由 RLinf 负责[轨迹收集](https://rlinf.readthedocs.io/en/release-v0.4/rst_source/concepts/trajectory_collector.html)、奖励处理和策略更新。将更新后的权重转换回可重载格式，在相同 LIBERO 任务和初始状态下与 SFT 策略比较。

<a name="agent-ready"></a>
### 1.6 面向 Agent 的模型接入与单步验证

开发者、Agent 和 CI 共用同一份样例。修改模型前，先读模型目录的 `AGENTS.md`，运行一次参数更新。修改后用相同权重、轨迹窗口和随机种子复跑，对比两次输出。整个过程只依赖训练包与该模型的运行环境。

#### 每个模型一份 AGENTS.md

`src/embodied/models/<模型名>/AGENTS.md` 只写模型特有信息。列出上游版本和关键文件、输入输出的形状与单位、冻结范围和损失归约规则，并给出样例命令、必需资产、预期结果和已知限制。通用安装步骤链接到仓库文档。

| 模型 | 修改前应了解的约定 | 单步样例应检查的结果 |
| --- | --- | --- |
| GR00T N1.7 | 处理器如何构造 `action_mask`，哪些动作属于补齐位 | 有效动作数与固定样本一致，动作损失与梯度有限，指定可训练参数发生更新 |
| OpenWAM-α | 两路相机各 9 帧对齐 32 步动作，冻结编码器，联合损失只加权一次 | 核对两路源帧和动作区间，记录总损失、视频与动作分项，检查冻结参数不变、联合更新生效 |

<a name="one-step"></a>
#### 每个模型一个最小可运行样例

`examples/<模型名>/train.py` 复用正式配方和训练入口，只固定一个小批次、随机种子和一次优化器更新。以下是拟提供的调用方式，权重和数据路径由本地配方指定。

```bash
python examples/groot_n17/train.py --output-dir outputs/groot-before
python examples/openwam_alpha/train.py --output-dir outputs/openwam-before
```

修改后换用新的输出目录，保留原始结果。缺少权重或数据时，样例列出缺失项并以非零状态退出。缩小模型和合成数据仅用于单独的冒烟测试，运行摘要应标明实际使用的资产。

<a name="training-feedback"></a>
#### 结构化训练反馈

每次运行在输出目录写入三份文件。多卡训练由主进程汇总写入，模型特有指标沿用原生日志名。无需安装 Agent SDK 或启动额外服务。

| 文件 | 内容 |
| --- | --- |
| `resolved_config.yaml` | 展开默认值后的配置、代码与模型版本、数据版本、后端和随机种子。排除凭据 |
| `metrics.jsonl` | 每次优化器更新一行，记录步号、窗口标识、损失、有效计数、梯度范数、最慢卡步时、取数等待与峰值显存。未采集的字段省略 |
| `summary.json` | 运行状态（`completed` 或 `failed`）、完成的更新数、单步检查结果、失败阶段与原因、产物相对路径 |

以下为 GR00T 的单行格式示例，数值仅用于说明字段。计时单位为毫秒，显存单位为 MiB。

```json
{"step":1,"window_ids":["episode-7@12"],"loss":0.35,"valid_action_elements":96,"grad_norm":0.81,"step_time_ms":823,"data_wait_ms":120,"peak_memory_mib":5120}
```

Agent 先检查退出状态和摘要，再比较窗口标识、监督计数及数值差异。样例只验证一次更新。正式加速结果由独立 Judge 使用真实数据和冻结基线复测，候选日志只供诊断。

## 2 通用 Coding Agent 与训练优化实验

**先把 GR00T 的一次优化做完整。** 人工确定训练量、精度要求、预算和允许修改的范围。通用 Agent 读取配方和诊断结果，在副本中试跑，提交源码、配置和复跑命令。每次试验记录改动、首个失败位置、耗时和卡时。独立评测端重跑候选，判定训练效果与性能。首期暂缓自研 Agent、常驻任务服务和自动改写工作流。

**怎样判断是否值得继续投入 RSI？** 固定模型版本、硬件、起始代码、评测规则和预算，依次比较通用 Agent、增加静态领域说明、再增加性能诊断工具、再加入人工审核的历史经验。每组重复运行，统计达标率、首次达标卡时、总卡时和最终吞吐。失败尝试计入预算，未达标任务单列。更换基础模型后重新跑通用 Agent 对照。

在 GR00T 上形成经验后，冻结工具和经验库，在留出的 π0.5、Fast-WAM 上复测。若通用 Agent 已能稳定达标，保留轻量工具即可。若经验迁移能稳定降低成本，再单独比较固定流程与允许 Agent 修改下一轮流程的实验组。流程版本和训练代码分别留档，使用新的留出任务验证自改进收益。

下文保留产品化设计。先通过会话和脚本验证试跑、回退与复跑，再根据实际并发和断线恢复需求决定是否建设模型页与任务服务。

### 2.1 从 AI 会话或模型页启动 GR00T 作业

> 用分配给我的 8 张昇腾卡，在 LIBERO Spatial 上微调 GR00T。先帮我找一套跑得更快的方案，策略效果要达标。今晚 10 点前结束，把能复跑的工程给我。

AI 从当前项目读取配方、数据和集群配额，将请求整理成一张任务卡。用户在对话中发起任务，或在模型页点击一次「开始优化」。两种入口提交同一份任务，用户无需选择并行参数、编写启动命令或持续保持会话在线。

| 任务卡 | 本次任务 |
| --- | --- |
| 训练对象 | GR00T N1.7、初始权重、LIBERO Spatial 数据版本和评测套件 |
| 优化目标 | 固定有效训练量，缩短从真实取数到参数更新完成的时间 |
| 质量要求 | 沿用已登记的数值容差、收敛要求与 LIBERO 成功率门槛 |
| 资源与停止条件 | 使用已分配的 8 卡，显示截止时间及时区、剩余卡时和预留验收时间。触及任一硬上限即停止 |
| 交付范围 | 返回经复测的训练工程和效果报告。若预算只够短程试验，提前标明只能交付探索结果 |

缺权重、缺资源授权或缺少质量标准时，只提示需要补齐的项。已有配方可直接训练，已有作业可从检查点继续。生成任务由任务服务按题面准备工作区，用户无需指定训练器或手写启动命令。

日常优化优先复用相同模型、数据、硬件和协议下已通过验收的工程。正式对照实验严格按题面提供初始资产。尚无合格参考的模型可开展探索性试跑，待领域负责人补齐训练语义和质量要求后再计分。

### 2.2 在配方副本上试跑与回退

**AI 负责理解目标、分析证据和提出修改。任务服务负责实际用卡、持久化进度、执行停止条件和交付结果。** 关闭对话后作业持续运行，重新打开可按任务 ID 查询、暂停、恢复或取消。只有训练完成并通过相应验收，任务才显示已验证的优化收益。

```mermaid
flowchart TD
    A["检查资产与预算"] --> B{"评测端有合格基线？"}
    B -->|无| C["独立端复跑参考"]
    C -->|合格| M{"题目提供训练工程？"}
    C -->|不合格或证据不足| X["交付诊断与待补项"]
    B -->|有| M
    M -->|提供| D["诊断当前版本"]
    M -->|不提供| N["从规格生成首个版本"]
    N --> F
    D --> E["修改并隔离试跑"]
    E --> F{"公开样例与开发集检查"}
    F -->|错误或退化| G["记录失败并保留可用版本"]
    F -->|有效| H["保留可复现候选"]
    G --> K{"继续搜索？"}
    H --> K
    K -->|继续| D
    K -->|结束且有候选| J["独立验收一次"]
    K -->|无候选并停止| X
    J -->|通过| Y["按题目交付工程与结果"]
    J -->|未达标或证据不足| X
```

[现有 GR00T 单步脚本](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/scripts/smoke_groot_n17.py)可作为公开检查的起点。任务服务保留原始配方，只向 Agent 开放工作副本。每个试验使用独立目录，按[结构化反馈](#training-feedback)记录修改前后的差异。进程异常退出且缺少摘要时，按失败处理并保留退出码和日志。每轮先核对同一批输入、梯度和参数更新，正确后关闭诊断采集再计时。检查失败时回到上一个可用版本，首轮失败则回到初始副本。

| 自研模块 | 关键动作 | 留存结果 |
| --- | --- | --- |
| 任务服务 | 解析目标，固定模型、数据、设备、修改权限、质量门槛和预算。相同提交请求只创建一个作业 | 任务清单、版本、作业 ID |
| 独立端基线管理 | 按代码、依赖、硬件、初始状态、数据与协议查找匹配记录。GR00T 缺合格基线时先对照独立 LeRobot 参考 | 基线版本与可用状态，生成任务不下发源码 |
| 性能诊断 | 将取数、解码、传输、VAE、主干、动作分支和通信对齐到同一次更新，定位最慢卡实际等待 | 逐卡时间线、待验证假设 |
| 候选生成 | 按题面选择修改副本或新建工程。首个生成版本先完成正确更新，后续按实测瓶颈逐项优化 | 完整快照、依赖清单、修改依据和父版本（如有） |
| 实验执行 | 在独立工作区启动，先核对输入、梯度与更新，再关闭采集做短程计时。异常时终止整组进程并释放资源 | 检查点、运行日志、耗时和失败成本 |
| 候选选择 | 从开发集通过的版本中提名一个可复跑快照。预留完整验收预算，达到目标、预算不足或无可验证假设时停止搜索 | 唯一提名、停止原因、累计成本 |
| 验收与交付 | 任务服务提交快照，独立端从原始状态重跑，交付服务按结果生成可下载工程和结论。隐藏验收结果不用于本轮再次搜索 | 验收结论、可复跑工程或诊断报告 |

后台记录每次试验占用的设备、起止时间和退出状态，失败与超时都计入成本。恢复时先查询调度器，避免重复占卡。训练恢复需同时还原优化器、随机状态和采样位置。候选失败只回退试验副本，保留用户原始工程。

#### 诊断示例 · OpenWAM-α 双相机读取

沿用[双相机配方](reference/OPENWAM_CASE.md)。每路窗口包含 9 帧，若相邻窗口只错开一次采样间隔，理论上可共享 8 帧。实际是否能复用，取决于采样顺序和窗口分配。 这个例子说明如何判断是否值得修改读取逻辑，目前尚无实测结论。

1. **判断瓶颈。** 对比真实取数与同内容批次回放，关联每卡源帧、解码次数、取数等待和完整步时。回放只用于诊断。
2. **选择改动。** 若重复解码拖慢最慢卡，先试同一进程内的帧复用。若窗口几乎不重叠，转查预取与传输。取数已被计算掩盖时，继续检查 VAE、联合注意力和通信。
3. **验证收益。** 核对两路图像、动作、补齐位和两项损失，再以真实读取计时。只减少解码次数、没有缩短完整更新耗时的方案不计加速。

### 2.3 打包候选工程与独立复跑

任务服务从公开检查通过的版本中提名一个完整快照。交付包包含源码、依赖锁定文件、配置、启动脚本、自定义算子和授权资产清单。独立端在干净环境中重建依赖，使用题目指定的初始状态复跑。复跑无需再次调用 Agent。

<a name="job-contract"></a>
#### 训练工程与评测端的接口

WorldTrainer、模型适配代码和数据管线是新仓内部接口。任务服务只需知道如何启动工程、获取训练记录和重载产物。标准配方与独立工程均通过各自的启动入口运行，Judge 无需导入候选的 Trainer 类或读取 Hyper 对象。

| 接口 | 约定 |
| --- | --- |
| 启动与恢复 | 接收任务清单、初始权重、样本计划、随机种子和输出目录。声明支持的恢复格式及设备要求 |
| 更新检查 | 按逻辑参数名对齐分片、梯度与更新。评测端对照独立输入记录和参考结果，核对全局样本、有效监督量及更新次数 |
| 导出与复跑 | 提供完整启动入口、依赖锁定文件、权重映射及处理器配置。由独立端重载策略，最终耗时由评测端采集 |

<a name="generation"></a>
### 2.4 后续扩展 · 从规格生成 GR00T 多卡微调工程

以 GR00T 在 LIBERO Spatial 上的微调为例。框架内优化可以直接调整已有配方的读取和预取策略。开放重构仍拿到这份工程，但可以替换训练循环、分片实现或整个后端。**从规格生成时，Agent 在空工作区开始，评测端保管参考训练工程。**

| 生成步骤 | Agent 的工作 | 可检查的结果 |
| --- | --- | --- |
| 读取任务规格 | 获取允许使用的模型定义、初始权重、数据说明、动作归一化规则、全局样本计划、更新规则、硬件预算与公开样例 | 列明输入与输出、必需依赖和允许使用的组件。缺少动作坐标或归约定义时先补齐规格 |
| 生成可运行工程 | 编写窗口读取、权重加载、模型调用、损失归约、反向与更新逻辑，提供启动入口 | 从公开样例完成一次更新，可按逻辑参数名导出梯度和更新结果 |
| 扩展到目标设备 | 选择并行后端与算子，补齐多卡同步、检查点恢复和策略导出 | 多卡训练量与单步更新符合题面，续训后可重载策略 |
| 独立复跑 | 锁定依赖并打包源码、配置、自定义算子和参数映射 | 在未挂载原工程、未安装新仓训练包的环境中，仅凭交付件和授权资产即可复跑 |

生成题允许使用的模型代码和底层库由出题人预先列明。可选用 Hyper 的题目允许单独依赖其分布式组件。限定原生 PyTorch 的对照组不安装 Hyper。两组均不提供参考工程的 AGENTS.md、单步训练脚本、历史补丁或可直接还原答案的缓存。公开输入与检查规则由题面单独提供。

#### 经验迁移与流程自改进的研究边界

以下对照留待已有工程可以稳定复跑后开展，具体设计见[研究问题](reference/RESEARCH_QUESTIONS.md)。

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

RSI 首轮只接入离线分析与计时检查，先用独立进程跑通完整流程。编译、仿真和热更新按实测瓶颈逐项接入，避免新模型接入被图捕获或仿真覆盖率阻塞。

## 3 Benchmark · 跨框架训练对照与 RSI 独立验收

| 评测 | 要回答的问题 | 交付结果 |
| --- | --- | --- |
| Training Benchmark | 同一模型换训练实现，时间和显存差在哪一步？ | 配置差异表、精度对照和性能报告 |
| RSI Benchmark | Agent 提交的工程能否保持策略效果，并缩短同等训练量的耗时？ | 独立复测记录、质量结论和达标后的加速比 |

两者共用[作业接口](#job-contract)、环境记录和产物归档。日常训练报告用于定位问题。正式成绩由独立 Judge 从提交的工程重新测量。

<a name="training-benchmark"></a>
### 3.1 Training Benchmark · 用同一份配置复跑不同实现

[当前基准](../benchmarks/training/README.md)默认将 GR00T N1.7、π0.5 与 LeRobot 对照，将 OpenWAM-α、Fast-WAM 与各自官方训练脚本对照。Torch 与 Hyper 的对照用于排查后端差异。四套模型均待实机标定。

1. **运行前列出差异。** 项目内两种后端共用模型配方。外部适配器生成原生配置和启动命令，由 `runner.py` 在各自环境中启动独立进程。逐项核对权重、样本顺序、可训练参数、全局 batch、精度和并行策略。方案中 π0.5 双卡 DDP 仅为配置示例。遇到未支持的策略，记录原因并跳过该项，禁止自动切换到 FSDP2。
2. **先核对输入和更新。** 两端独立读取原始样本，核对相机、轨迹、监督量、噪声和时间步，再检查分项损失、梯度、冻结权重、更新前后参数以及 Adam 状态。证据不足时停止默认计时。双相机手工样例用于检查两端可能共有的数据处理错误。
3. **核实计时窗口。** 当前测量在线端到端训练。核对预热后和结束时的 Adam 步数及权重变化，按实际监督量检查每步工作。全局吞吐按真实样本数除以最慢卡的窗口耗时计算。后续增加预加载和缓存模式以定位取数开销。

官方默认配置、同配置对照和各自优化结果分栏展示。只有硬件、训练语义、并行策略和计时范围一致且精度通过的结果，才计算同配置吞吐比。配置字段、重复次数与归档要求见[跨框架训练基准](TRAINING_BENCHMARK.md)。

<a name="rsi-benchmark"></a>
### 3.2 RSI Benchmark · GR00T 等效训练加速

**领域专家决定训练目标和允许改动的范围，评测维护者校准并冻结判题程序。** Agent 可以提出题目草案、生成测试用例和运行公开检查。只有审核后的题目进入正式题库。普通用户选择已发布任务即可。

#### 建立 LIBERO Spatial 独立训练参考

> 在题目分配的昇腾设备上，缩短 GR00T N1.7 在 LIBERO Spatial 上完成指定训练量的时间。保持输入、动作监督、更新语义和策略效果符合题目要求，交付可独立复跑的工程。

[GR00T 候选题](reference/rsi-tasks/GR00T-DRAFT.md)仍待人工审核和标定。先核对 NVIDIA 官方实现的输入、动作表示与训练目标，独立运行 LeRobot 并记录与新项目共享的依赖。两条路径使用相同初始权重、数据版本和有效训练量。

在相同的 LIBERO 任务和初始状态下，分别评测微调前策略、LeRobot 微调策略和新项目未优化配方训练出的策略。按[验收协议](reference/ACCEPTANCE.md)核对学习曲线、多任务成功率和重复运行波动。确认训练有效且可复现后，冻结新项目的 Hyper FSDP2 未优化版本、数值容差、策略质量门槛和计时规则。旧分支只供核对训练语义。

#### 将候选题制成 Harbor 任务包

拟在新仓以 `benchmarks/rsi/tasks/groot_libero/` 组织首题。下表列出开发分工，文件名以 Harbor 约定和本项目拟定内容区分。

| 文件或资产 | 负责人 | 具体内容 |
| --- | --- | --- |
| `instruction.md` | 模型负责人 | 题面、可修改范围、参考输入、公开自测方法、交付格式和计分规则 |
| `task.toml` | 评测维护者 | 固定题目版本、超时、交付文件和验收环境模式。资源上限以实际标定为准 |
| `environment/` | 平台开发者 | 检查驱动、依赖和设备。优化题提供工程副本，生成题只挂载允许的资产、规格与公开检查 |
| `checks/`（项目自定义） | 模型负责人 | 提供公开的同输入对齐、多卡归约、断点恢复样例，构建时放入开发环境 |
| `tests/test.sh` 与 `tests/verify.py` | 评测维护者 | 前者由 Harbor 调用，后者是本题的验收入口，调度独立复测并写入 `/logs/verifier/reward.json` |
| 独立端资产 | 任务方 | 隐藏轨迹、随机种子、可信基线与原始记录。与公开题目按版本绑定，不随候选工程交付 |

##### Harbor 与 RSI-Infra Bench 的代码参考

[RSI-Infra Bench 的评测协议](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/cfbb5ab6e65528c3f98f61202453303b67a8fb8a/docs/eval-protocol.md)规定每道题的代码版本、训练工作量、设备、数值要求和计时规则。[Harbor](https://github.com/harbor-framework/harbor/blob/b53b8134e1241686dca7759af188f987ecc48e8b/src/harbor/trial/trial.py#L583-L668)负责组织一次 Agent 运行及后续验证。下面按 [LLaVA 题目](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/cfbb5ab6e65528c3f98f61202453303b67a8fb8a/tasks/llava/instruction.md)实际使用的 Harbor 0.24.0 说明接入方式，源码链接均固定到所查版本。

| 执行环节 | 上游实际代码 | 具身框架的实现 |
| --- | --- | --- |
| 定义任务 | [task.toml](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/cfbb5ab6e65528c3f98f61202453303b67a8fb8a/tasks/llava/task.toml) 分开配置 Agent 10 小时、Verifier 4 小时，声明 2 张 H200 和要收集的文件 | 每题分别登记优化预算、复测预算和交付目录。昇腾卡型与设备分配由执行环境适配，不能直接套用 H200 配置 |
| 准备基线 | [entrypoint.sh](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/cfbb5ab6e65528c3f98f61202453303b67a8fb8a/tasks/llava/environment/entrypoint.sh) 在开放给 Agent 前运行准备脚本，成功后写入就绪标记 | 核对权重、数据清单、参考结果和设备，任一不符时停止启动并给出缺失项 |
| 运行 Agent | Harbor [BaseAgent](https://github.com/harbor-framework/harbor/blob/b53b8134e1241686dca7759af188f987ecc48e8b/src/harbor/agents/base.py#L326-L383) 提供 `setup` 和 `run`，后者接收题面、环境与上下文 | 实现 `EmbodiedAgent` 适配器。准备公开工具，调用自研 Pipeline，在分配的环境内试验并持续记录成本。换其他 Agent 时保持题目不变 |
| 公开自测 | LLaVA 的[快速检查与正式检查](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/cfbb5ab6e65528c3f98f61202453303b67a8fb8a/tasks/llava/instruction.md#L75-L89)分开，Agent 不能运行最终模式 | 提供小批次对齐与短程计时。开发结果供选优使用，正式模式由独立端启动 |
| 执行验收 | [test.sh](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/cfbb5ab6e65528c3f98f61202453303b67a8fb8a/tasks/llava/tests/test.sh) 调用 [verify.py](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/cfbb5ab6e65528c3f98f61202453303b67a8fb8a/tasks/llava/tests/verify.py#L150-L195)，后者负责调用 Judge 并转换判定结果 | 验收脚本校验提交物，在干净环境启动候选。独立检查训练量、数值、训练效果和性能 |
| 返回成绩 | [reward 函数](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/cfbb5ab6e65528c3f98f61202453303b67a8fb8a/tasks/llava/tests/verify.py#L47-L66) 要求完整检查通过才接受加速比。[Harbor Verifier](https://github.com/harbor-framework/harbor/blob/b53b8134e1241686dca7759af188f987ecc48e8b/src/harbor/verifier/verifier.py#L243-L268) 读取奖励文件 | 按题目记录 `accepted`，加速题另报 `speedup`。失败原因、曲线、设备和版本单独写入详细报告 |

**先验证昇腾执行环境。** 用最小双卡样例检查设备分配与回收、HCCL 初始化、超时后整组退出、文件转交和独立环境复跑。验证 Agent 不可改写判题逻辑或奖励文件。若现有运行环境无法满足隔离要求，先通过集群独立作业执行复测，保留统一题面与验收接口。

#### 独立 Judge 的正确性检查与负例测试

LLaVA [数据检查](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/cfbb5ab6e65528c3f98f61202453303b67a8fb8a/tasks/llava/instruction.md#L116-L130)核对每个优化器步的全局样本及重复次数，允许样本改变所在设备和微步。具身训练同样应允许重新分卡，同时核对轨迹窗口、源帧、动作与监督范围。

先在固定样本和随机状态下比对处理后的输入、有效动作数、损失、梯度、参数更新和优化器状态。多步运行再检查累积和中断续训。不同分片按逻辑参数名还原，允许更换分卡方式。

**判题程序先跑正例和负例。** 正常重放应通过正确性检查，原样提交不应获得加速奖励。分别注入相机错帧、动作掩码翻转、重复样本、错误归约和漏更新。例如双卡有效动作数分别为 1 和 3，损失和分别为 2 和 12，全局均值应为 3.5。若先求局部均值再平均得到 3，判题器必须拒绝。漏判时修正检查并重新标定。

#### 独立复测策略效果与端到端耗时

日常跨框架对照由训练基准工具直接运行，无需 Harbor。正式 RSI 评测或 Agent 对照实验由 Harbor 控制单次试验的时限和环境，自研 Pipeline 作为参评 Agent 运行，只能使用题目分配的资源。Harbor 调用独立 Judge，Pipeline 无权选择最终复测结果。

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
        Agent->>Agent: 生成或修改工程并运行公开检查
    end
    Agent-->>Harbor: 提名一个完整快照
    Harbor->>Judge: 收集并转交候选工程
    Judge->>Judge: 重建环境并复测
    Judge-->>Harbor: 写入成绩和验收记录
    Harbor-->>Owner: 汇总成本、结果和失败原因
```

LLaVA 采用同容器断网复测，[验收脚本](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/cfbb5ab6e65528c3f98f61202453303b67a8fb8a/tasks/llava/tests/verify.py#L169-L187)清理遗留进程，再以受限用户运行判题任务。具身正式评测优先采用 Harbor 的 [separate 模式](https://github.com/harbor-framework/harbor/blob/b53b8134e1241686dca7759af188f987ecc48e8b/src/harbor/models/task/config.py#L559-L588)。[独立环境执行路径](https://github.com/harbor-framework/harbor/blob/b53b8134e1241686dca7759af188f987ecc48e8b/src/harbor/trial/trial.py#L898-L949)会把声明的产物转交给验收环境，因此提交物必须包含完整代码和构建依赖，不能依赖搜索期间留下的进程、缓存或未提交文件。

新容器只隔离前一轮工作区。验收端还需将候选进程与持有隐藏数据、参考结果和成绩写权限的进程分开。只允许可信评测程序写最终成绩。新环境仍需使用相同设备规格，并在同一复测环境内重跑基线。

**效果复测。** 独立端从题目规定的初始权重启动训练，检查有效训练量与收敛曲线，重载导出策略，在相同隐藏任务和初始状态下与参考策略配对评测。开发集结果只用于候选选择。

**计分规则**　固定全局有效样本和更新次数，单独核对有效动作及视频预测位置。按[验收协议](reference/ACCEPTANCE.md)关闭性能采集，从真实取数计时至参数更新完成，取最慢卡耗时。每组按基线、候选、基线依次实测，用两次基线平均耗时除以候选耗时，跨组取中位数。未通过质量验收或收益未超过波动范围时不宣称加速。失败和超时计入总卡时及预定运行次数。

**结果分类。** 违反训练要求或运行失败时记录失败原因。训练合格但未取得稳定收益时单列加速未达标。若参考运行异常、设备故障或证据缺失，单列为待复测，不能当作有效的零加速测量。预定运行清单和实际资源开销均保留。

#### 同一题目下的实现权限

| 评测方式 | Agent 的起点与权限 | 结论范围 |
| --- | --- | --- |
| Hyper 专项 | 从冻结工程副本出发，保留题面指定的 Hyper 训练路径与 FSDP2，检查实际执行路径 | 衡量框架内可获得的收益 |
| 开放重构 | 从同一工程副本出发，可保留、替换或绕过 Hyper，支持自定义算子与训练循环 | 衡量放宽权限的收益，记录最终使用的组件 |
| 从规格生成 | 只提供模型资产、任务规格及交付接口，允许自行选择技术栈 | 衡量独立生成工程的能力。另做仅提供 PyTorch 与额外提供 Hyper 的配对对照，衡量框架贡献 |

首轮先做前两组，保持设备、数据、Agent、预算与判题器一致。开放组也可以使用 Hyper，因此两组差值只能说明放宽修改权限的影响。

**独立生成分两步评价。** 先检查工程能否在干净环境完成等效训练、续训和策略重载，记录首次正确更新、首次质量达标的卡时以及达标率。再对通过质量验收的工程比较吞吐和总成本。生成成功但速度未提升时，记录生成达标，加速项不得分。比较 Hyper 的贡献时，两组只改变是否提供 Hyper，另行记录实际调用的组件。

## 4 实施顺序与交付

<a name="release-plan"></a>
### 4.1 发布与联调顺序

[开发任务表](IMPLEMENTATION_TASKS.md)按交付件列出 21 项工作。下表说明各阶段可以交付什么，以及哪些工作可并行开展。

| 阶段 | 交付内容 | 完成条件 |
| --- | --- | --- |
| 首版训练框架 | 训练包、Hyper 与 Torch 两种后端、数据和评测工具、GR00T 与 OpenWAM-α 配方 | 两套模型分别验证单卡、两种 FSDP2 的更新与同后端续训，导出模型可独立重载。Torch 路径在未安装 Hyper 和 RSI 的环境回归 |
| 首版策略评测 | GR00T 策略推理、LIBERO 多任务报告和 OpenWAM-α 离线预测 | 导出前后动作可对照，回合可按任务与初始状态复跑，离线报告含有效计数 |
| 同步建设 Training Benchmark | GR00T、OpenWAM-α 的配置适配、精度对照与性能报告 | 可从同一配置复跑支持的实现，定位首个差异，按计时范围查找基线 |
| 标定 RSI Benchmark | GR00T 独立训练参考、Harbor 任务包、判题和复测脚本 | 质量门槛已标定，判题程序通过正负例检查，昇腾双卡可回收资源并转交工程 |
| 通用 Agent 试验 | GR00T 配方副本、预算记录、诊断工具与复跑包 | 比较各组达标率与首次达标卡时，冻结经验后在留出模型上复测，再决定是否自研编排和自改进流程 |
| 扩展模型与自主生成 | 按[模型接入顺序](#models)补齐其余四套配方。独立生成以 GR00T 为首个用例 | 各模型分别交付可运行配方。生成工程在未安装新仓训练包的环境完成多卡更新、续训和策略导出 |
| 后续 RL 对接 | GR00T 与 RLinf 的可选适配样例 | 先复现批量采样，再按选定算法验证更新，导回策略并复用 LIBERO 评测 |

**公共工程与首版同步交付。** 参考 Hyper 的[安装脚本](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/setup.py)梳理依赖，单独发布训练包，RSI 和 Harbor 按需安装。CI 分后端执行[单步样例](#one-step)，检查三份输出的格式和更新结果，再验证续训与重载。两套入门示例分别给出数据准备、权重获取、训练和评测步骤。模型贡献指南列出适配接口、回归样例及支持的硬件和依赖版本。

### 4.2 用户收到的交付件

**常规训练**直接提供训练记录、可恢复检查点、导出模型和对应处理器配置。 运行评测后另附离线误差或分任务成功率、回合明细与环境配置。

**跨框架训练对照**提供原始及生效配置、差异表、环境与版本清单、复跑命令、逐步 `metrics.jsonl`、汇总 `summary.json` 和对比报告。

**优化与生成任务**在任务页显示进度、停止原因、已消耗卡时和验收状态。用户可下载以下交付件，复跑无需再次调用智能体。

| 交付件 | 内容 | 使用方式 |
| --- | --- | --- |
| 训练工程 | 完整源码快照、最终配方、依赖锁定文件、启动入口、权重和数据版本清单 | 在干净环境恢复授权资产并重复运行。自定义算子和代码改动随工程交付 |
| 训练产物 | 完成训练时提供检查点、策略权重或模型、处理器与归一化统计，附适用范围 | 继续训练、导出或接入 LIBERO。仅做短程优化时标明检查点用途 |
| 效果报告 | 基线与候选的训练量、吞吐、峰值显存、曲线、任务效果、成本和验收结论 | 查看收益来自何处、哪些条件下有效、哪些检查尚未完成 |
| 复现记录 | 任务清单、环境、版本差异、试验记录、失败原因和回退版本 | 从指定版本重放开发试验，不包含隐藏验收数据、密钥或未授权资产 |

**优化失败时保留原工程，独立生成失败时交付诊断记录。** 若候选通过质量检查但没有稳定加速，报告实测差异。若预算不足以完成验收，只交付标有“待验收”的试验快照和待补项。平台内部另行沉淀经审核的 Skill、回归用例与流程版本，不自动公开用户代码和日志。
