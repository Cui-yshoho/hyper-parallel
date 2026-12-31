# 具身训练框架与 Embodied Infra Bench · 独立建仓方案

[文档首页](README.md) · [方案设计](DESIGN_NOTES.md) · [开发任务表](IMPLEMENTATION_TASKS.md) · [跨框架训练基准](TRAINING_BENCHMARK.md)

[代码目录](#layout) · [面向 Agent 的设计](#agent-ready) · [模型依赖](#model-dependencies) · [模型训练前向](#trainable-model) · [训练入口](#unified-trainer) · [双后端](#backends) · [GR00T 接入](#groot-integration) · [OpenWAM-α 接入](#openwam-integration) · [Runtime 使用条件](#model-runtime) · [策略推理与仿真](#evaluation) · [RL 对接](#rl-integration) · [训练对照](#training-benchmark) · [公开仓与私有仓](#repositories) · [Harbor 复用范围](#harbor) · [独立实现](#generation) · [GR00T 候选题](#rsi-benchmark) · [RSI 研究](#research)

**项目交付具身训练框架、Training Benchmark 和 Embodied Infra Bench。** 框架提供可复跑的模型配方。Training Benchmark 对照不同训练实现，建立精度和性能基线。Embodied Infra Bench 面向通用 Coding Agent，评估它能否在给定资源内缩短训练时间并保持策略效果。

**RSI 是后续研究方向。** 先用同一套题目衡量通用 Agent 的能力，再研究历史经验和优化流程能否迁移到新模型。训练框架可以独立运行，评测任务可选择 Harbor 或已有集群执行工具。

**当前进展。** 九个已接入任务均由仓内模型提供可反向的训练目标，WorldTrainer 负责更新。各任务复用组件和外部参考的范围见[训练验证记录](../benchmarks/training/README.md#modeling)。[Fast-WAM Training](../benchmarks/infra/fastwam-training/instruction.md) 已提供题面与自测。

## 1 具身训练框架

### 1.1 整体架构与仓库边界

**当前开发方式。** 训练项目暂放在 Hyper 仓库根目录的 `embodied/`，本节目录树为目标布局。模型与任务代码在子项目中演进，通用基础设施在 Hyper 独立演进。实验期间通过版本组合验证两边的修改，详见[开发边界与实验基准](../AGENTS.md)。

WorldTrainer 负责常规训练。评测团队从实测问题中选题，公开训练目标和验收标准。Agent 可优化授权副本，也可按任务规格独立构建训练工程，独立评测端负责复测。下图展示目标架构。

#### 训练、自动优化与交付

```mermaid
flowchart TD
    U["训练用户"] -->|常规训练| T["WorldTrainer"]
    C["训练配方"] --> T
    D["DataPipeline"] -->|轨迹批次| T
    T -->|调用前向| R["可训练模型"]
    T -->|同步与分片| H["HyperParallel 或 PyTorch"]
    T --> W["续训检查点"]
    T -->|按需导出| X["模型权重与处理器"]
    X --> I["策略推理"]
    I -->|动作| L["LIBERO"]
    L -->|下一步观测| I
    L --> Q["分任务成功率"]
    X --> O["离线动作与视频误差"]
    C --> K["Training Benchmark"]
    O1["外部训练实现"] --> K
    T -->|训练记录| K
    O2["特性对照或 Agent 实现"] -.-> K
    K -->|标定后冻结| F["训练基线"]
    S["Embodied Infra Bench 公开任务"] --> P["通用 Coding Agent"]
    C -->|按题面提供副本| P
    P -->|优化已有工程或独立构建| A["候选工程"]
    A --> J["独立 Judge"]
    F --> J
    V["隐藏测试"] --> J
    J --> E["复跑工程与验收报告"]
```

<a name="layout"></a>
#### 代码目录

包名暂用 `embodied`。每个模型在自己的目录中定义输入、前向、损失和导出。新模型提供训练配方、单步样例和测试，在 `registry.py` 登记名称。下图展示仓库布局，各模型目录按实际需要组织。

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
│   │   ├── cosmos3_generator_edge/ # 纯视频生成
│   │   ├── cosmos3_edge/           # OpenWAM 联合训练
│   │   ├── cosmos3_nano/           # DROID 八卡联合训练
│   │   ├── cosmos3_reasoner_edge/  # 视频理解
│   │   └── cosmos3_reasoner_nano/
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
├── benchmarks/
│   ├── training/
│   │   ├── configs/              # 跨框架实验配置
│   │   ├── adapters/             # 各实现的配置、启动命令和指标映射
│   │   ├── runner.py             # 调度独立进程与重复试验
│   │   ├── metrics.py            # 统计耗时、吞吐与显存
│   │   ├── continuity.py         # 梯度累积、断点恢复与曲线对照
│   │   └── report.py             # 归档实验配置和测量结果
│   └── infra/
│       └── fastwam-training/     # 题面、运行规格与公开自测
└── docs/
```

**模型目录从 `model.py` 和 `AGENTS.md` 开始。** 模型结构、前向、损失和简单的权重加载可以放在一起，让开发者和 Agent 从一个文件读懂主要计算。能直接调用的上游组件就地使用。

- 数据处理涉及多视角拼接、时序对齐或动作变换时，单独放入 `processor.py`。
- 构建与训练配置较长、影响阅读前向逻辑时，再拆出 `recipe.py`。简单配置和参数分组可与模型放在一起。
- 复杂权重映射可拆出模型专用的 `checkpoint.py`。公共 `checkpoint.py` 负责训练状态和续训。

| 新仓模块（拟） | 维护职责 | 与其他项目的关系 |
| --- | --- | --- |
| `train.py`、`trainer.py`、`checkpoint.py` | 构建训练对象，调度反向和更新，保存与恢复训练状态 | 参考 Hyper 已有实现，训练包自行维护公共接口 |
| `models/` | 按任务维护模型构建、输入、前向、损失、参数组与导出 | 兼容上游权重和训练语义，按需复用模型组件 |
| `data/` | DataPipeline 读取轨迹、对齐多路观测与动作、组织批次并恢复采样位置 | [本地读取 LeRobot v3](../src/embodied/data/lerobot_v3.py)，模型侧处理观测、状态和监督目标，支持按窗口回放 |
| `evaluation/` | 重载导出模型，计算动作与视频误差，运行 LIBERO 闭环 | 训练用户可以独立调用。正式成绩由评测端复测后写入 |
| `integrations/rlinf/`（规划） | 将模型的批量采样和训练前向接入 RLinf | 环境交互、轨迹收集与强化学习更新交给外部框架，常规训练无需安装 RLinf |
| `benchmarks/training/` | 跨框架精度与性能对照、双后端续训检查 | 公开运行方式、测量口径与已复核结果 |
| `benchmarks/infra/` | 发布题目、初始工程版本与自测样例 | 正式评测由[私有评测仓](#repositories)独立执行 |
| `distributed/` | 按配置选择一种后端，管理设备网格、分片、梯度同步、裁剪和分布式存储 | 按需导入，原生 PyTorch 路径可在未安装 Hyper 的环境中运行 |

新仓独立发布安装包、兼容矩阵、模型文档与贡献指南，统一接收模型适配和性能问题。通用分片、通信和数据调度能力继续在 HyperParallel 维护。

<a name="model-dependencies"></a>

#### 模型实现与外部依赖

**每个任务在仓内维护一份面向训练的模型实现。** 模型定义可微分的前向、监督目标和损失，直接接入 WorldTrainer。保留官方权重兼容性，按需复用 Transformers 的配置、基础组件和输出类型。优化时优先修改受限的计算环节，避免为不同后端复制整套模型。

| 阶段 | 开发重点 | 进入下一步的依据 |
| --- | --- | --- |
| 接入 | 加载官方权重，核对上游是否提供可训练的前向与损失。缺失时在仓内补齐 | WorldTrainer 能直接调用模型完成真实参数更新，并通过外部基线对照 |
| 替换组件 | 针对具体问题，用 PyTorch 实现受限的前向、损失或注意力计算 | 复测表明训练结果符合容差，且原有依赖冲突或优化限制已解决 |
| 性能优化 | 在同一份模型上启用算子、分片、重计算或图编译 | 固定训练量，逐项比较性能和显存，保留可复跑的基线 |

若上游组件稳定、高效，也能满足并行和编译需求，就继续使用。只有多个任务出现相同需求且行为一致时，再提取公共代码。

| 依赖 | 取舍 |
| --- | --- |
| PyTorch、PyYAML、NumPy | 保持[基础安装](../pyproject.toml)简洁。[注册表](../src/embodied/models/registry.py)只导入选中的配方 |
| Transformers、Diffusers、PyArrow、PyAV | 按配方安装。PyArrow 和 PyAV 读取本地轨迹，Transformers 和 Diffusers 提供配置、Tokenizer、处理器、VAE 和基础层，记录版本和共享范围。模型内部可以沿用 HF 输出，在返回 Trainer 前取出训练损失与日志指标 |
| 上游训练框架 | 完整训练入口用于 Benchmark。现有配方若依赖上游训练配置、执行器或私有函数，先明确影响，再逐项替换妨碍独立运行、升级或优化的部分 |
| 本地代码 | 掌握样本窗口、监督目标、冻结与参数分组、更新顺序及导出。模型特有代码可以直接调用所需组件，避免为每个外部包再套一层接口 |

独立环境仅安装本项目和声明的组件，移除上游训练仓、训练脚本及源码搜索路径。记录实际导入版本和权重来源。独立训练使用仓内模型和数据读取器。LeRobot 等上游训练包只在参考环境使用。LIBERO 闭环另需仿真依赖。

**发布与评测分开推进。** 训练包按模型配方和回归结果发布。首题通过基线标定、隔离检查和判题审计后再开放计分，详见[实施顺序](#release-plan)。

<a name="unified-trainer"></a>
### 1.2 WorldTrainer 与训练入口

<a name="trainable-model"></a>

#### 模型提供训练前向，WorldTrainer 推进更新

[WorldTrainer](../src/embodied/trainer.py) 已经直接调用分片或包装后的模型。沿用现有接口，输入按模型保留字典或元组格式。

```python
loss, metrics = self.forward_model(inputs)
```

模型返回可反向的标量损失和用于记录的分项指标。若沿用 Transformers 的 `ModelOutput`，在模型出口提取 `loss`，仅对日志值调用 `detach()`。配方负责构建、冻结和组批，Trainer 无需识别模型类型。一次更新中，反向、裁剪和优化器更新各自只有一个调用方。

**上游只有推理接口时**，先核对论文或官方训练配方中的预测目标、掩码与归约，再实现训练前向。保留推理用的采样和解码接口，训练直接调用可微分的网络层。

| 任务 | 仓内模型需要提供的训练逻辑 |
| --- | --- |
| 视频与动作联合训练 | 区分条件帧和预测帧，构造视频与动作的加噪输入和目标，应用各自掩码，分项损失只加权一次 |
| 纯视频生成 | 冻结 VAE 可在无梯度模式下编码。用可训练的 Transformer 预测目标，保留损失到生成分支的梯度 |
| 视频问答 | 构造移位标签，屏蔽条件与补齐位置，仅对有效回答计算损失。验证训练分支的梯度 |

[Edge Generator](../src/embodied/models/cosmos3_generator_edge/model.py) 已将冻结视频编码与可微的生成前向分开。噪声、时间步和目标可由模型目录中的函数按配方准备，支持固定输入回放。只有推理权重、缺少公开训练定义时，记录采用的假设与验证范围，暂不宣称复现官方训练。

参考 VeOmni 的 [Qwen3-VL](https://github.com/ByteDance-Seed/VeOmni/blob/4aea3e00d0dfae436414ea6959e897d89d1c9943/veomni/models/transformers/qwen3_vl/modeling_qwen3_vl.py) 和 [Cosmos3 MoT](https://github.com/ByteDance-Seed/VeOmni/blob/4aea3e00d0dfae436414ea6959e897d89d1c9943/veomni/models/seed_omni/modules/cosmos3/mot/modeling.py)，前者复用 Transformers 配置、旋转位置编码和输出类型，自己组织多模态前向和训练损失。后者在模型中安排双流位置、注意力与逐层计算。这里按任务保留对应计算，直接复用稳定的基础层。

**公共能力按需复用。** 优先使用已有训练循环和后端。模型特有的参数分组、调度或分片逻辑保留在模型目录。无需为接入增加统一基类、第二套训练循环或仅转发损失的包装。

```mermaid
flowchart TD
    Y["训练配方"] --> E["train.py"]
    E -->|按模型名加载| M["models/registry.py"]
    E -->|按后端名加载| B["distributed/"]
    M -->|模型专用处理器| D["data/loader.py"]
    M -->|构建与冻结| F["可训练模型"]
    B --> H["hyper.py"]
    B --> P["torch.py"]
    H --> S["分片后的模型"]
    P --> S
    F --> S
    D -->|训练批次| T["WorldTrainer"]
    T -->|调用前向| S
    S -->|损失与指标| T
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
| 模型与配方 | 模型定义训练前向与损失，配方选择参数组、加载方式与数据处理 | 模型返回总损失和分项指标，组批时提供有效计数与归约约定 |
| `DataPipeline` 数据供给 | 读取轨迹、对齐多路观测和动作，按采样计划组批 | 带样本索引、时间位置和有效掩码的批次 |
| 分布式后端 | 初始化进程组，包装模型，执行同步和全局裁剪，读写分片状态 | 已包装模型、梯度归约约定与后端状态 |

**更新与恢复。** [WorldTrainer](../src/embodied/trainer.py) 已在分片后调用 `recipe.optimizer`，检查可训练参数恰好覆盖一次，并调用后端裁剪。下表给出复用边界，各配方可沿用有效的专属实现。

| 能力 | 公共逻辑 | 配方保留 |
| --- | --- | --- |
| Optimizer | Trainer 调度清梯度和更新，共用配置可复用 AdamW 构建逻辑 | 冻结范围、参数组顺序、超参及专用优化器 |
| Scheduler | 按实际完成的更新推进学习率，恢复后衔接下一步 | 预热、分组倍率和变化曲线。扩散加噪时间表始终属于模型 |
| 梯度裁剪 | 累积完成后由后端按分片布局计算全局范数，裁剪一次 | 声明裁剪范围及阈值，DROID 保留参数顺序与跨卡归约方式 |
| Checkpoint | 保存与恢复参数、优化器、步数和随机状态，校验续训兼容性 | 权重映射、资产清单、旧版本默认值和额外状态。导出权重单独处理 |

当前 `learning_rate(step)` 会为所有参数组写入同一学习率，仅适用于单一曲线。有独立倍率时须逐组验证。Cosmos3-Nano 的仓内 AdamW 保留动作头的五倍学习率。每次更新后保存 EMA 和下一步的两组学习率，随优化器一起恢复。
<a name="model-runtime"></a>

#### Runtime 的使用条件

**先用模型自己的 `forward` 表达固定计算顺序。** 只有运行时需要协调多个模块的设备、通信或跨步状态，且普通模型函数难以独立完成时，才在该模型下增加 `runtime.py`。

| 具体情况 | 实现位置 | 是否增加 Runtime |
| --- | --- | --- |
| GR00T 的视觉语言主干和动作头随一次策略调用完成计算 | `groot_n17/model.py` 封装策略前向和动作监督 | 无需增加 |
| OpenWAM-α 每步按固定顺序编码、卸载冻结模块，再联合预测 | `openwam_alpha/model.py` 调用仓内联合前向，按配方管理条件编码 | 无需增加 |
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
        T->>T: 通过配方准备条件输入
        T->>R: 调用已分片模型，计算联合目标
        R-->>T: 总损失与分项指标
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

[OpenWAM-α 配方](../src/embodied/models/openwam_alpha/model.py)在组批时准备条件输入，[JointWAM.forward](../src/embodied/models/openwam_alpha/flow.py) 组织两路加噪、预测和掩码归约。视频和动作权重只应用一次，分项损失仅用于日志。WorldTrainer 按累积窗口的有效计数缩放总损失。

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

**数据与模型的边界**　冻结的 VAE 可由配方在组批时调用。参与训练的编码器应在可微前向中执行。离线特征由 DataPipeline 索引和读取，核对编码器版本、预处理配置和源帧。在线增强改变编码输入时保留在线编码。

#### VeOmni 的 DROID 样本构造流程

**同一条 DROID 轨迹，训练目标决定了哪些窗口可用、如何构造动作。** VeOmni 在[转换阶段](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/scripts/seed_omni/data/convert_cosmos3_droid.py#L155-L173)逐帧滑动，每个完整窗口写一行 Parquet。动作和状态已按窗口截取，视频只记录原文件位置与时间范围。训练时可以按窗口打乱和分片，无需预先切出大量短视频。

| [DROID 配方](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/configs/seed_omni/Cosmos3/cosmos3_nano/action/train/droid.yaml#L1-L11) | [轨迹来源](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/scripts/seed_omni/data/convert_cosmos3_droid.py#L222-L232) | [动作处理](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/veomni/models/seed_omni/modules/cosmos3/action/processing.py#L60-L102) |
| --- | --- | --- |
| WAM | 成功轨迹，33 帧 | 初始状态占一行，后接 32 步关节与夹爪指令。共占 33 个动作侧 token，预测步数为 32 |
| 前向动力学 | 成功和失败轨迹，17 帧 | 相邻末端位姿求差得到 16 步动作，配合夹爪指令作为视频预测条件 |

**在线读取与组批。** [DROID 适配器](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/veomni/data/seed_omni/preprocess/cosmos3_droid.py#L26-L100)将窗口起点换算为三路相机各自的读取时间，已截取的动作不再偏移。[数据变换](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/veomni/data/seed_omni/seedomni_transform.py#L235-L253)读取媒体，再调用各模块的 CPU 处理器。[视频处理器](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/veomni/models/seed_omni/modules/cosmos3/vae/processing.py#L109-L157)将腕部画面放在上方，两路外部画面缩小后并排放在下方，按视频形状估算 token 数。动作处理器转换夹爪开合方向、补齐维度并记录实际宽度。[默认配方](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/configs/seed_omni/Cosmos3/cosmos3_nano/action/train/droid.yaml#L55-L87)开启动态组批，微批预算为 45,056 token。[整理函数](https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/veomni/data/seed_omni/collator.py#L101-L124)检查字段一致性，保留每个样本的多模态列表。在线 VAE 编码仍由模型执行。

#### 新仓的读取与恢复流程

同一条轨迹可按任务建立不同的窗口索引。LeRobot v3 格式按字段偏移取数，已有原生索引的数据集可以直接接入。保留原始视频和各模型的输入格式，无需统一转存 Parquet。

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
### 1.4 Models · 各训练任务的依赖与调整顺序

沿用 [VeOmni 的模型组织方式](https://github.com/ByteDance-Seed/VeOmni/tree/4aea3e00d0dfae436414ea6959e897d89d1c9943/veomni/models)，将模型特有的层、输入转换和权重映射留在各模型目录。WorldTrainer 只接收可训练模型和批次。下表列出各模型负责的计算，以及外部参考与项目侧共享的组件。复跑范围和结果见[解耦与性能复测](../benchmarks/training/MODELING.md)和[前一轮记录](../benchmarks/training/README.md#modeling)。

| 训练任务 | 仓内训练前向 | 复用与冻结范围 |
| --- | --- | --- |
| [Fast-WAM](../src/embodied/models/fastwam/policy.py) | `FastWAM.forward` 追加状态 token，首帧作为条件，视频和动作分别采样时间、加噪和归约 | 组批时在线运行冻结的 UMT5 和 Diffusers VAE。只注册 `mot` 和 `proprio_encoder`，保持权重键和导出格式 |
| [GR00T N1.7](../src/embodied/models/groot_n17/model.py) | `GR00T.flow_loss` 组织状态丢弃、时间离散化、动作 DiT 和掩码均值。Isaac 模式直接选择对应的噪声采样 | [仓内网络](../src/embodied/models/groot_n17/network.py)冻结[仓内 Qwen3-VL](../src/embodied/models/modeling_qwen3_vl.py)，DiT 自行计算注意力，复用 Diffusers 的投影和前馈层。仓内处理器、动作头和参数分组直接对接 NVIDIA 权重 |
| [π0.5](../src/embodied/models/pi05/model.py) | `PI05.flow_loss` 组织前后缀、分块注意力掩码、位置、联合预测和速度损失。LeRobot 监督 7 维，OpenPI 监督 32 维 | [仓内联合注意力](../src/embodied/models/pi05/network.py)连接[仓内 PaliGemma 与 Gemma](../src/embodied/models/pi05/modeling_gemma.py)。冻结前者，训练动作专家及投影 |
| [OpenWAM-α](../src/embodied/models/openwam_alpha/alpha.py) 与 [Cosmos3-Edge](../src/embodied/models/cosmos3_edge/backbone.py) | [JointWAM](../src/embodied/models/openwam_alpha/flow.py) 负责双路目标与归约。α 采用双专家，Edge 使用同一生成主干处理视频和动作 | α 冻结文本和 VAE，Edge 冻结理解分支和 VAE。保留动作优先的裁剪顺序，Edge 单独分片 FP32 时间投影 |
| [Edge Generator](../src/embodied/models/cosmos3_generator_edge/model.py) | `Generator.forward` 对全部视频潜变量做速度回归，输入可固定噪声和时间步 | 复用 Diffusers 冻结 VAE 和位置构造，在[仓内 Transformer](../src/embodied/models/modeling_cosmos3.py) 上只训练生成分支 |
| [Edge](../src/embodied/models/cosmos3_reasoner_edge/model.py) 与 [Nano Reasoner](../src/embodied/models/cosmos3_reasoner_nano/model.py) | `Reasoner.forward` 执行视频问答，模型按各自序列布局移位标签，仅监督回答和结束符 | Edge 冻结 SigLIP2，训练投影和语言模型。Nano 冻结 Qwen3-VL 的视觉嵌入和块，保留视觉合并层梯度 |
| [Cosmos3-Nano DROID](../src/embodied/models/cosmos3_nano/network.py) | `Nano.forward` 组织三路视频、动作及文本的联合训练，排除条件帧和补齐通道 | 冻结 Wan VAE，保留八卡分片、分组 AdamW、两组学习率、EMA 和 DCP |
| Cosmos-Predict2.5 | Bridge 动作条件视频预测，待接入 | 与无动作输入的文生视频分开评测 |

#### 模型分片与重计算

π0.5 与 GR00T 默认按根模块分片。`model_args.shard_blocks` 通过 `fsdp_units()` 声明真正执行 `forward` 的子模块。π0.5 的 18 层动作专家各自接收冻结的对应语言层。GR00T 提供 4 层视觉语言混合块和 32 层动作 DiT。Torch 和 HyperParallel 后端继续排除冻结参数，剩余参数由根模块管理。`model_args.activation_checkpointing` 独立控制非重入重计算，保留随机状态，推理时关闭。

两项开关写入断点签名，关闭时兼容旧训练。恢复旧策略只接受整组匹配的 `policy.model.` 或 `_groot_model.` 前缀，先校验全部本地张量的键、形状和类型，再加载状态。新 GR00T 断点同时校验具身类型映射和处理器配置。外部格式的键名只用于导入、导出和对照取证。

[Wan 联合层](../src/embodied/models/wan/dit.py)直接调用两个专家的 `prepare` 和 `finish`。当前保留根模块分片。若引入逐层分片，需先让成对的专家层经 `block(...)` 触发分片钩子，再核对权重映射、前反向、续训和性能。

[配置](../src/embodied/config.py)和[断点](../src/embodied/checkpoint.py)中的模型专属校验随对应配方整理，保留旧断点兼容检查。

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

1. **读取轨迹。** [GR00T 配方](../src/embodied/models/groot_n17/model.py)通过仓内 `action_windows` 构建窗口，用元信息和统计量初始化[仓内处理器](../src/embodied/models/groot_n17/processor.py)。`Recipe.batch` 按 `action_mask` 统计有效动作坐标。
2. **构建模型。** [训练配方](../src/embodied/recipes/groot_n17.yaml)指定初始权重与处理器。`GR00T.forward` 在 BF16 自动混合精度下执行动作监督。FSDP2 默认包装根模块，训练时经 `model(batch)` 触发分片钩子。
3. **训练与交付。** 模型返回动作损失和日志指标。按有效坐标归约时，WorldTrainer 汇总各卡和累积窗口的计数后缩放损失。导出后重载策略与处理器，运行 LIBERO。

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
2. **构建模型。** [仓内加载器](../src/embodied/models/openwam_alpha/checkpoint.py)按配置构建 `Alpha`，转换 Wan VAE 权重名称，再严格加载完整权重。保留旧版导出与训练断点的键名映射。

3. **联合更新。** 组批时编码条件，`JointWAM` 在前向中调用主干。只对加权总损失反向。冻结编码器按固定次序使用和卸载，视频与动作分支共用一次更新。若后续需要跨微批异步调度，再按[Runtime 使用条件](#model-runtime)增加局部实现。
4. **复测。** 用相同窗口、噪声和权重比较两套后端的分项指标与参数更新。GR00T 示例选用 Hyper、OpenWAM-α 示例选用 Torch，两套模型均计划在两个后端验证。

#### 新模型接入时的职责划分

| 需求 | DataPipeline | 模型适配代码 | WorldTrainer |
| --- | --- | --- | --- |
| GR00T 动作微调 | 对齐观测、动作区间与补齐位 | 调用策略模型，返回动作损失和有效计数 | 按有效动作量归约 |
| Cosmos-Predict2.5 动作条件视频预测 | 提供首帧、目标帧与已知动作 | 接入官方视频编码、采样和去噪目标，动作只作条件 | 沿用累积与更新流程 |
| OpenWAM-α 联合训练 | 提供双相机窗口与动作序列 | 调用原生联合前向，保留视频与动作指标 | 用总损失反向，分项记录 |

<a name="evaluation"></a>
### 1.5 策略推理与仿真评测

**GR00T 已有 LIBERO Spatial 双端实测，后续配方沿用配对评测。** [四套配方已完成导出和独立进程重载](../QUICKSTART.md)。重载检查权重和配置能否恢复，离线预测检查输出误差，仿真评测检查策略能否根据新观测持续调整动作并完成任务。

#### 从训练导出到策略推理

启用 `--export` 后，[checkpoint.export](../src/embodied/checkpoint.py) 调用模型的 `Recipe.export` 写入 `export/`。评测进程通过 [reload_model](../src/embodied/evaluation/reload.py) 恢复原生模型并切换到评测模式。续训使用另存的训练检查点。仿真依赖仅在运行闭环时加载。

| 模型 | 当前代码 | 下一步 |
| --- | --- | --- |
| GR00T N1.7 | [模型配方](../src/embodied/models/groot_n17/model.py)导出权重、配置与前后处理器。当前重载仍需原始模型和处理器路径 | 固定同一条观测与指令，对比导出前后的动作，核对双相机顺序、相对动作基准、反归一化和夹爪方向 |
| OpenWAM-α、Cosmos3-Edge WAM | 训练和权重重载已独立。[LIBERO 路径](../src/embodied/evaluation/wam_libero.py)仍调用 OpenWAM 加载与去噪调度 | 单独替换这两处调用，先对照固定观测下的动作，再做配对闭环 |
| π0.5 | [模型配方](../src/embodied/models/pi05/model.py)导出权重和前后处理器。重载需要原分词器路径，已验证 50 步动作预测 | 用同一组初始状态复测 LIBERO 多任务闭环 |
| Fast-WAM | [模型配方](../src/embodied/models/fastwam/model.py)导出专家、状态投影、配置与统计。重载需要 Wan 编码器，已验证 32 步动作预测 | 扩展到多条轨迹，核对不同任务的动作误差 |

[单窗口预测入口](../src/embodied/evaluation/predict.py)支持 π0.5 和 Fast-WAM，复跑命令见[入门指南](../QUICKSTART.md)。离线评测复用 [errors.py](../src/embodied/evaluation/errors.py)。动作还原到物理量纲，排除补齐步和无效坐标，按维度统计平均绝对误差。视频固定条件帧、随机种子与预测区间，在像素空间逐帧统计误差，掩码排除条件帧。两项均报告有效计数。

#### GR00T 在 LIBERO 中的单回合执行流程

```mermaid
sequenceDiagram
    participant E as 评测程序
    participant P as GR00T 策略
    participant L as LIBERO 环境
    E->>P: reset 清空动作队列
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

[动作队列](../src/embodied/evaluation/vla_libero.py)将主相机、腕部相机、机器人状态和指令交给各模型的处理器。队列耗尽时调用 `predict_action_chunk`，解码后按执行长度逐步返回动作。[公共评测程序](../src/embodied/evaluation/libero.py)只要求策略提供 `reset`、`act` 和 `close`。七维动作是 LIBERO 控制器的约定。当前命令行入口支持 GR00T 和 π0.5，其他策略可实现同一接口后调用 `evaluate_libero`。

**成功率按任务统计。** 固定任务列表、初始状态、种子、仿真预热步数和回合上限，配对比较微调前后的策略。以 `info["is_success"]` 判定成功，报告成功回合数、总回合数、成功率和 95% 置信区间。达到步数上限仍未成功的回合计入分母。另需保存初始状态标识和结束原因，执行异常单列，回合缺失时标记结果不完整。

[旧分支的试跑](reference/STATUS.md)仅供追溯。[已有的 GR00T 多任务结果](../benchmarks/training/README.md#groot-ddp)来自旧配方，本轮只复核固定观测下的动作。日常评测使用公开任务，Embodied Infra Bench 正式验收由独立 Judge 在隐藏任务上重新执行。仿真耗时与训练吞吐分开报告。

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

`src/embodied/models/<模型名>/AGENTS.md` 标明核心前向入口、直接复用的组件与版本、输入输出形状与单位、冻结范围和损失归约。给出最小样例、必需资产、预期结果及对应基线。通用安装步骤链接到仓库文档。

| 模型 | 修改前应了解的约定 | 单步样例应检查的结果 |
| --- | --- | --- |
| GR00T N1.7 | 处理器如何构造 `action_mask`，哪些动作属于补齐位 | 有效动作数与固定样本一致，动作损失与梯度有限，指定可训练参数发生更新 |
| OpenWAM-α | 两路相机各 9 帧对齐 32 步动作，冻结编码器，联合损失只加权一次 | 核对两路源帧和动作区间，记录总损失、视频与动作分项，检查冻结参数不变、联合更新生效 |

<a name="one-step"></a>
#### 每个模型一个最小可运行样例

每个任务保留一份最小 WorldTrainer 样例。用真实权重和一个有效批次完成更新，检查分项损失、训练分支梯度和冻结参数。以下为框架入口示例。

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

## 2 Training Benchmark · 建立可复跑的训练基线

<a name="training-benchmark"></a>
### 2.1 端到端训练与固定输入对照

| 评测范围 | 从哪里开始 | 结果能说明什么 |
| --- | --- | --- |
| 端到端训练 | 同一批原始样本，两端分别读取、解码、组批和更新 | 完整训练流程的正确性、吞吐与显存。共用的处理器或损失仍需独立样例核验 |
| 固定输入 | 重放指定边界的张量、掩码、噪声与时间步 | 定位前反向和参数更新差异，记录计算耗时及显存。注明是否包含编码器 |

**对照对象和指标分开选。** 官方实现、开源框架、WorldTrainer 与 Agent 提交都可作为对照对象。两种范围均可评价精度和性能。后端、重计算、异步预取等按基线开关比较。例如预取测端到端吞吐，分片可先用固定输入检查梯度，再测完整训练。

**统一按训练入口接入。** 固定上游版本，在各自环境运行原生脚本，保存配置、补丁和指标。现有 [Worker](../benchmarks/training/worker.py) 内部调用适配代码。后续将启动和采集从框架名判断中分离，具体见[基准方案](TRAINING_BENCHMARK.md)。上游完整工程由原仓维护。

[当前记录](../benchmarks/training/README.md)中，GR00T 与 LeRobot 已有八卡 1,500 步和 100 对闭环回合对照。Isaac-GR00T 和 OpenPI 的输入回放只验证模型更新。Cosmos3-Nano 的[独立 DROID 对照](../benchmarks/training/README.md#nano-standalone)涵盖原始数据到优化器更新，未评估策略成功率。

### 2.2 从训练记录到评测基线

1. 固定代码、硬件、模型资产、数据版本、有效训练量和计时区间。相同输入的短程诊断与保留原生采样和调度的性能测试分别归档。
2. 诊断时核对全量张量摘要及保留的数值。证据不足时标为 `inconclusive`。计时轮另查真实监督量、Adam 步数和权重变化，防止预热后跳过更新。
3. 独立评测端复跑参考实现，标定数值容差、策略质量和性能波动后，才能冻结正式基线。日常报告保留测量条件，不从不同设备或训练语义推算加速比。详见[训练基准方案](TRAINING_BENCHMARK.md)。

### 2.3 诊断示例 · OpenWAM-α 双相机读取

沿用[双相机配方](reference/OPENWAM_CASE.md)。每路窗口包含 9 帧，若相邻窗口只错开一次采样间隔，理论上可共享 8 帧。实际是否能复用，取决于采样顺序和窗口分配。帧复用收益待实测。

1. **判断瓶颈。** 对比真实取数与同内容批次回放，关联每卡源帧、解码次数、取数等待和完整步时。回放只用于诊断。
2. **选择改动。** 若重复解码拖慢最慢卡，先试同一进程内的帧复用。若窗口几乎不重叠，转查预取与传输。取数已被计算掩盖时，继续检查 VAE、联合注意力和通信。
3. **验证收益。** 核对两路图像、动作、补齐位和两项损失，再以真实读取计时。只减少解码次数、没有缩短完整更新耗时的方案不计加速。

## 3 Embodied Infra Bench · 从出题到独立验收

![Embodied Infra Bench 流程图，左侧标定训练基线，右侧分组评估框架优化与独立构建](assets/embodied-infra-bench.svg)

**图 · 从训练基线到 Agent 独立验收。** 第一阶段由评测团队对照 WorldTrainer 与官方或开源实现，虚线表示可选的独立参考。第二阶段按题面分发起始工程或训练规格。两条路径使用同一套验收标准，分别报告达标率、成本和加速比。Harbor 格式用于交接任务，执行工具可替换。

**首个交付目标是 GR00T N1.7 在 LIBERO Spatial 上的等效训练加速题。** 当前有一份[候选题面](reference/rsi-tasks/GR00T-DRAFT.md)，正式题为 0 道。领域负责人审核训练目标、允许修改的范围和评分规则，评测维护者标定基线并冻结判题程序。Agent 可辅助起草题面和构造测试。

<a name="repositories"></a>
### 3.1 公开仓与私有评测仓

公开部分先放在 `embodied/benchmarks/infra/`。私有评测仓暂称 `embodied-eval`，下表为拟建目录。题目按任务 ID、版本和起始提交关联两个仓库，私有文件从创建起单独管理。表中公开任务路径相对于 `benchmarks/infra/`。

| 内容 | 公开仓 · 开发者和解题 Agent | 私有评测仓 · 评测维护者和可信执行端 |
| --- | --- | --- |
| 题目 | `tasks/groot_libero/instruction.md` 说明目标、可改范围、联网规则、允许依赖和评分公式。`task.toml` 声明预算、资源、交付路径和版本 | `tasks/groot_libero/` 保存隐藏窗口、随机种子、评测清单及冻结版本对应关系 |
| 初始工程与参考 | `environment/` 提供可重建环境、授权资产说明，框架优化题另附起始工程，`checks/` 提供公开样例 | `reference/` 保存独立参考代码与优化参考实现，`baseline/` 保存冻结基线、重复测量和标定记录。大文件按受控存储地址及摘要登记 |
| 判题 | 公开输入输出要求、容差、质量门槛、时间边界、失败分类和申诉所需信息 | `tests/test.sh` 调用 `judge/`，独立核对训练语义、效果与性能。`audit/` 保存未公开的正负例和审计记录 |
| 结果 | 发布脱敏报告、配置和获准公开的复跑工程 | 保留完整运行轨迹、逐卡证据、隐藏测试结果和复核记录，按权限访问 |

**权限边界。** 可信执行端按版本组装任务，只把审核过的文件快照交给解题端。出题与解题可使用同一种 Codex 模型，解题端使用全新会话与独立工作区，不继承个人凭证、私有仓授权、出题历史或共享缓存。公开过的答案和用例只用于开发回归。允许检索公开实现的任务应明示复用规则。考察独立实现时限制网络、工具及版本历史。

```mermaid
flowchart TD
    P["公开仓 · 题面与初始工程"] --> S["解题沙箱 · 通用 Agent"]
    S -->|仅转交声明的文件| A["候选工程快照"]
    A --> V["独立验收环境"]
    H["私有仓 · 冻结基线与隐藏用例"] --> J["可信 Judge"]
    V -->|提交受限作业| R["昇腾训练进程"]
    J -->|下发本次必要输入| R
    R --> T["评测端采集训练证据"]
    T --> J
    J --> O["验收结论与脱敏报告"]
```

独立验收环境从干净状态开始。候选工程在权限更低的训练作业中运行，只能访问本次输入和指定输出目录。隐藏测试清单、参考输出和成绩写权限留在可信端。即使候选工程已转入新容器，也不能让它与 Judge 共用可写目录或凭证。

<a name="harbor"></a>
### 3.2 Harbor 的可复用能力与自研范围

采用类似 [Harbor 任务配置](https://github.com/harbor-framework/harbor/blob/40e942491c849dadf9316b6e8ea66e7735ab33ad/src/harbor/models/task/config.py#L853-L880) 的文件约定。**首题先固定题面、环境、交付目录和验收入口。** 选用 Harbor 时直接调用已有组件。使用现有集群作业系统时，只需按相同约定启动、交接和返回结果。训练包无需依赖 Harbor。下表基于源码审阅，昇腾联调待完成。

| 环节 | 采用 Harbor 时可以复用 | 具身项目负责 |
| --- | --- | --- |
| 任务和预算 | [JobConfig](https://github.com/harbor-framework/harbor/blob/40e942491c849dadf9316b6e8ea66e7735ab33ad/src/harbor/models/job/config.py#L550-L576) 管理重复试验、并发、重试与阶段超时 | 人工冻结资源和预算。对接调度器，按每次实际占卡时间累计卡时，失败与重试也计入 |
| 环境隔离 | [Docker 环境](https://github.com/harbor-framework/harbor/blob/40e942491c849dadf9316b6e8ea66e7735ab33ad/src/harbor/environments/docker/docker.py#L374-L395) 管理容器与网络策略，可按需[接入其他环境](https://github.com/harbor-framework/harbor/blob/40e942491c849dadf9316b6e8ea66e7735ab33ad/src/harbor/environments/factory.py#L390-L414) | 默认 GPU 请求面向 NVIDIA。先验证昇腾镜像、NPU 分配、HCCL、只读资产、网络白名单和整组回收 |
| Agent 启动 | [Codex 适配器](https://github.com/harbor-framework/harbor/blob/40e942491c849dadf9316b6e8ea66e7735ab33ad/src/harbor/agents/installed/codex.py#L2293-L2314) 执行 CLI 并收集输出 | 该启动路径绕过 CLI 内层沙箱。外层必须限制挂载、凭证与网络，分别验证准备、解题、验收阶段。首期沿用通用 Agent |
| 轨迹记录 | [Codex 轨迹转换](https://github.com/harbor-framework/harbor/blob/40e942491c849dadf9316b6e8ea66e7735ab33ad/src/harbor/agents/installed/codex.py#L1978-L2006) 输出 `trajectory.json`，按 [ATIF 步骤](https://github.com/harbor-framework/harbor/blob/40e942491c849dadf9316b6e8ea66e7735ab33ad/src/harbor/models/trajectories/step.py#L20-L64) 记录工具调用、返回和可用的消耗信息 | 用 `trial_id` 关联一次解题，`run_id` 关联每次训练。补记代码版本、设备、窗口、真实更新、失败原因和卡时，检查轨迹缺失 |
| 工程交接 | [Trial](https://github.com/harbor-framework/harbor/blob/40e942491c849dadf9316b6e8ea66e7735ab33ad/src/harbor/trial/trial.py#L1071-L1134) 在独立环境接收声明的 Artifacts | 限定交付目录，核对源码快照、依赖、配置与启动脚本。在没有原工作区和 Agent 的条件下重建 |
| 独立判题 | [Verifier](https://github.com/harbor-framework/harbor/blob/40e942491c849dadf9316b6e8ea66e7735ab33ad/src/harbor/verifier/verifier.py#L199-L310) 执行测试脚本并读取奖励文件 | 受限作业执行候选，可信端计时、复核梯度与策略效果，只有 Judge 可写分数。详细证据与奖励分开保存 |

采用 Harbor 时显式指定[独立验收模式](https://github.com/harbor-framework/harbor/blob/40e942491c849dadf9316b6e8ea66e7735ab33ad/src/harbor/models/task/config.py#L587-L606)。未配置独立环境且省略模式时会沿用解题环境。以下为配置片段，完整任务另需标定设备、超时和网络策略。

```toml
artifacts = ["/workspace/submission/"]

[verifier]
environment_mode = "separate"
```

<a name="job-contract"></a>
#### 训练工程与评测端的接口

WorldTrainer、模型适配代码和数据管线是新仓内部接口。执行端只需知道如何启动工程、获取训练记录和重载产物。标准配方与独立工程均通过各自的启动入口运行，Judge 无需导入候选的 Trainer 类或读取 Hyper 对象。

| 接口 | 约定 |
| --- | --- |
| 启动与恢复 | 接收任务清单、初始权重、样本计划、随机种子和输出目录。声明支持的恢复格式及设备要求 |
| 更新检查 | 按逻辑参数名对齐分片、梯度与更新。评测端对照独立输入记录和参考结果，核对全局样本、有效监督量及更新次数 |
| 导出与复跑 | 提供完整启动入口、依赖锁定文件、权重映射及处理器配置。由独立端重载策略，最终耗时由评测端采集 |

#### 公开任务实例对照

[RSI-Infra Bench 的评测协议](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/cfbb5ab6e65528c3f98f61202453303b67a8fb8a/docs/eval-protocol.md)规定每道题的代码版本、训练工作量、设备、数值要求和计时规则。以下四项参考其 LLaVA 任务。

| 执行环节 | 上游实际代码 | 具身框架的实现 |
| --- | --- | --- |
| 定义任务 | [task.toml](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/cfbb5ab6e65528c3f98f61202453303b67a8fb8a/tasks/llava/task.toml) 分开配置 Agent 10 小时、Verifier 4 小时，声明 2 张 H200 和要收集的文件 | 每题分别登记优化预算、复测预算和交付目录。昇腾卡型与设备分配由执行环境适配，不能直接套用 H200 配置 |
| 准备基线 | [entrypoint.sh](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/cfbb5ab6e65528c3f98f61202453303b67a8fb8a/tasks/llava/environment/entrypoint.sh) 在开放给 Agent 前运行准备脚本，成功后写入就绪标记 | 核对权重、数据清单、参考结果和设备，任一不符时停止启动并给出缺失项 |
| 公开自测 | LLaVA 的[快速检查与正式检查](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/cfbb5ab6e65528c3f98f61202453303b67a8fb8a/tasks/llava/instruction.md#L75-L89)分开，Agent 不能运行最终模式 | 提供小批次对齐与短程计时。开发结果供选优使用，正式模式由独立端启动 |
| 执行验收 | [test.sh](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/cfbb5ab6e65528c3f98f61202453303b67a8fb8a/tasks/llava/tests/test.sh) 调用 [verify.py](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/cfbb5ab6e65528c3f98f61202453303b67a8fb8a/tasks/llava/tests/verify.py#L150-L195)，后者负责调用 Judge 并转换判定结果 | 验收脚本校验提交物，在干净环境启动候选。独立检查训练量、数值、训练效果和性能 |

<a name="rsi-benchmark"></a>
### 3.3 GR00T 候选题 · 等效训练加速

> 在题目分配的昇腾设备上，缩短 GR00T N1.7 在 LIBERO Spatial 上完成指定训练量的时间。保持输入、动作监督、更新语义和策略效果符合题目要求，交付可独立复跑的工程。

[GR00T 候选题](reference/rsi-tasks/GR00T-DRAFT.md)仍待人工审核和标定。先核对 NVIDIA 官方实现的输入、动作表示与训练目标，独立运行 LeRobot 并记录与新项目共享的依赖。两条路径使用相同初始权重、数据版本和有效训练量。

在相同的 LIBERO 任务和初始状态下，分别评测微调前策略、LeRobot 微调策略和新项目未优化配方训练出的策略。按[验收协议](reference/ACCEPTANCE.md)核对学习曲线、多任务成功率和重复运行波动。确认训练有效且可复现后，冻结新项目的 Hyper FSDP2 未优化版本、数值容差、策略质量门槛和计时规则。旧分支只供核对训练语义。

#### 在公开样例上开发，提交一个可复跑版本

以下流程适用于已有工程优化和按规格独立构建。允许修改的代码、公开样本和预算由题面固定。开发集可重复试跑，隐藏验收结果不回传给本轮搜索。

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

**先验证昇腾执行环境。** 用最小双卡样例检查设备分配与回收、HCCL 初始化、超时后整组退出、文件转交和独立环境复跑。验证 Agent 不可改写判题逻辑或奖励文件。若现有运行环境无法满足隔离要求，先通过集群独立作业执行复测，保留统一题面与验收接口。

#### 独立 Judge 的正确性检查与负例测试

LLaVA [数据检查](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/cfbb5ab6e65528c3f98f61202453303b67a8fb8a/tasks/llava/instruction.md#L116-L130)核对每个优化器步的全局样本及重复次数，允许样本改变所在设备和微步。该规则可供后续跨卡调度题参考。

GR00T沿用[候选题面](reference/rsi-tasks/GR00T-DRAFT.md)规定的样本交付顺序。允许内部重排读取后恢复原序。若后续开放跨卡重排，另发任务版本，逐步核对样本、噪声绑定和全局归约。精度检查覆盖输入、有效动作数、损失、梯度、参数更新、Adam 状态、累积和断点恢复。

**判题程序先跑正例和负例。** 正常重放应通过正确性检查，原样提交不应获得加速奖励。分别注入相机错帧、动作掩码翻转、重复样本、错误归约和漏更新。例如双卡有效动作数分别为 1 和 3，损失和分别为 2 和 12，全局均值应为 3.5。若先求局部均值再平均得到 3，判题器必须拒绝。漏判时修正检查并重新标定。

**复核误判。** 用等价参数改名、稀疏位置更新检查误拒，用冻结权重变化、非有限值和计时阶段跳过更新检查漏判。公开回归用例之外，另留未公开变体。对异常高分或集中失败的提交，结合 Agent 轨迹与训练证据定位第一处偏差，修复后对同批提交复评，报告通过率、分差和排序变化。

#### 独立复测策略效果与端到端耗时

```mermaid
sequenceDiagram
    participant Owner as 出题与评测团队
    participant Harbor as 任务执行端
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
    Judge->>Judge: 调度受限训练作业并独立复测
    Judge-->>Harbor: 写入成绩和验收记录
    Harbor-->>Owner: 汇总成本、结果和失败原因
```

**效果复测。** 独立端从题目规定的初始权重启动训练，检查有效训练量与收敛曲线，重载导出策略，在相同隐藏任务和初始状态下与参考策略配对评测。开发集结果只用于候选选择。

**计分规则**　固定全局有效样本和更新次数，单独核对有效动作及视频预测位置。按[验收协议](reference/ACCEPTANCE.md)关闭性能采集，从真实取数计时至参数更新完成，取最慢卡耗时。每组按基线、候选、基线依次实测，用两次基线平均耗时除以候选耗时，跨组取中位数。未通过质量验收或收益未超过波动范围时不宣称加速。失败和超时计入总卡时及预定运行次数。

**结果分类。** 违反训练要求或运行失败时记录失败原因。训练合格但未取得稳定收益时单列加速未达标。若参考运行异常、设备故障或证据缺失，单列为待复测，不能当作有效的零加速测量。预定运行清单和实际资源开销均保留。

#### 同一题目下的实现权限

| 评测方式 | Agent 的起点与权限 | 结论范围 |
| --- | --- | --- |
| Hyper 专项 | 从冻结工程副本出发，保留题面指定的 Hyper 训练路径与 FSDP2，检查实际执行路径 | 衡量框架内可获得的收益 |
| 开放重构 | 从同一工程副本出发，可保留、替换或绕过 Hyper，支持自定义算子与训练循环 | 衡量放宽权限的收益，记录最终使用的组件 |
| 按规格独立构建 | 提供任务规格、授权资产与交付接口，Agent 自行实现训练流程 | 衡量从零构建可复跑训练系统的能力。按实际采用的技术栈记录结果 |

框架优化题可细分为 Hyper 专项和开放重构。两组保持起始工程、硬件、数据、Agent、预算与判题器一致。开放组仍可调用 Hyper，两组差值只反映放宽权限的影响。独立构建题单独出题、单独计分。

<a name="generation"></a>
### 3.4 按规格独立构建训练系统

**任务边界。** Agent 从空工作区开始，获得模型定义、权重、原始轨迹、训练规则、设备预算和公开检查。评测端不提供 WorldTrainer、上游 Trainer、完整训练脚本或私有参考答案。允许使用题面声明的模型组件、张量库、通信库和自定义算子。原生 PyTorch 是首选实现方式，其他技术栈只要满足设备和交付要求也可参评。

以 GR00T 为例，公开规格写明相机视角、动作坐标、窗口补齐、有效动作掩码和全局归约口径。独立构建题与已有工程优化题共用[交付接口](#job-contract)，Judge 按逻辑参数和实际训练行为检查结果。

| 生成步骤 | Agent 的工作 | 可检查的结果 |
| --- | --- | --- |
| 读取任务规格 | 获取允许使用的模型定义、初始权重、数据说明、动作归一化规则、全局样本计划、更新规则、硬件预算与公开样例 | 列明输入与输出、必需依赖和允许使用的组件。缺少动作坐标或归约定义时先补齐规格 |
| 生成可运行工程 | 编写窗口读取、权重加载、模型调用、损失归约、反向与更新逻辑，提供启动入口 | 从公开样例完成一次更新，可按逻辑参数名导出梯度和更新结果 |
| 扩展到目标设备 | 选择并行后端与算子，补齐多卡同步、检查点恢复和策略导出 | 多卡训练量与单步更新符合题面，续训后可重载策略 |
| 独立复跑 | 锁定依赖并打包源码、配置、自定义算子和参数映射 | 在未挂载原工程、未安装新仓训练包的环境中，仅凭交付件和授权资产即可复跑 |

**独立构建分两步评价。** 先检查工程能否在干净环境完成等效训练、续训和策略重载，记录首次正确更新、首次质量达标的卡时以及达标率。再对通过质量验收的工程比较吞吐和总成本。工程通过质量验收但速度未提升时，记录构建达标，加速项不得分。

<a name="research"></a>
## 4 RSI · 经验迁移与流程自改进研究

**先测通用 Coding Agent 的表现。** 固定基础模型版本、起始工程、设备、预算和 Judge，逐项加入领域说明、性能诊断工具、审核后的历史经验。每组重复运行，公布达标次数与计划尝试总数、成功尝试的首次达标卡时、总卡时和最终吞吐。未达标及超时单列，评测基础设施异常按预先公布的规则复跑。更换基础模型后重新建立对照。

GR00T 用于形成经验。冻结工具和经验库后，选取未参与调优的配方做留出评测。已用于开发的 Fast-WAM 公开题不计入留出结果。若经验能稳定降低达标成本，再将允许修改诊断顺序、候选筛选和停止规则的流程与固定流程对照。使用新的留出任务，计入改写流程的成本，保持题目和判题器不变。单次工程提速只证明该任务上的优化收益。详见[研究问题](reference/RESEARCH_QUESTIONS.md)。

### 4.1 HyperInfraRSI 诊断工具

按 [HyperInfraRSI a71bb4f8](https://github.com/mindspore-ai/hyper-infrarsi/blob/a71bb4f8bca901c1592ba8e4a8390339ee2961f0/README.md) 核对。[当前工作流](https://github.com/mindspore-ai/hyper-infrarsi/blob/a71bb4f8bca901c1592ba8e4a8390339ee2961f0/docs/tutorials/workflow.md)由 Codex 或 OpenCode 会话管理试验，任务方独立验收。下表的直接复用指沿用上游工具或函数，尚未在四套具身配方上完成集成测试。

| 接入方式 | 上游能力 | 新仓需要做的工作 |
| --- | --- | --- |
| 直接复用 | [Profile Toolkit](https://github.com/mindspore-ai/hyper-infrarsi/blob/a71bb4f8bca901c1592ba8e4a8390339ee2961f0/infrarsi/tools/profiler/README.md) 离线分析设备空闲、算子与通信等待 | 提供兼容的采集清单。视频源帧、解码进程与训练步的关联由新仓记录 |
| 直接复用 | [step_times](https://github.com/mindspore-ai/hyper-infrarsi/blob/a71bb4f8bca901c1592ba8e4a8390339ee2961f0/infrarsi/agent/harness/measurement.py) 检查各卡记录完整性并取每步最大耗时 | 定义从真实取数至更新完成的计时边界，生成逐卡记录 |
| 直接选用 | [通用 Skills](https://github.com/mindspore-ai/hyper-infrarsi/blob/a71bb4f8bca901c1592ba8e4a8390339ee2961f0/infrarsi/agent/skills/README.md) 的算子融合、激活管理等方法 | 按硬件和任务筛选，补充相机、动作、掩码和视频编码诊断规则 |
| 适配后接入 | [compile_pipeline](https://github.com/mindspore-ai/hyper-infrarsi/blob/a71bb4f8bca901c1592ba8e4a8390339ee2961f0/infrarsi/compiler/api.py) 与 [CompiledTrainer](https://github.com/mindspore-ai/hyper-infrarsi/blob/a71bb4f8bca901c1592ba8e4a8390339ee2961f0/infrarsi/trainer/README.md) | 先对单个可捕获子图验证分支输入、冻结范围和梯度归约。保留原训练路径作对照 |
| 适配后接入 | [离线仿真](https://github.com/mindspore-ai/hyper-infrarsi/blob/a71bb4f8bca901c1592ba8e4a8390339ee2961f0/infrarsi/preflight/README.md) 与[常驻试验](https://github.com/mindspore-ai/hyper-infrarsi/blob/a71bb4f8bca901c1592ba8e4a8390339ee2961f0/infrarsi/preflight/hot_reload/README.md) | 校准设备与算子成本。仅对固定布局且状态兼容的候选热切换。改变进程组、数据管线或无法重置缓存时重新启动 |
| 复用部分检查 | [任务定义](https://github.com/mindspore-ai/hyper-infrarsi/blob/a71bb4f8bca901c1592ba8e4a8390339ee2961f0/infrarsi/agent/harness/baseline.py)与[独立评测](https://github.com/mindspore-ai/hyper-infrarsi/blob/a71bb4f8bca901c1592ba8e4a8390339ee2961f0/infrarsi/agent/harness/acceptance.py) | 沿用工件身份和记录校验思路。上游按固定 token 数计量、交替配对计时。具身评测另行实现有效样本计数、闭环质量检查和前后两次基线复测 |

首轮优先验证离线分析和步时检查，按实际瓶颈选择后续工具。首版暂缓自研 Agent、常驻任务服务与递归优化系统。

## 5 实施顺序与交付

<a name="release-plan"></a>
### 5.1 发布与联调顺序

[开发任务表](IMPLEMENTATION_TASKS.md)列出各项工作与当前进展。框架和训练对照可独立发布，首道 Agent 任务须先完成以下标定与审计。

| 阶段 | 交付内容 | 完成条件 |
| --- | --- | --- |
| 训练框架与策略评测 | 面向训练的模型实现、WorldTrainer 配方及单步样例 | 九项训练已接入，变更后按任务核验梯度与更新。WAM 闭环依赖另行验收 |
| Training Benchmark | 外部训练对照、精度记录与在线性能报告 | 固定原生配置和版本，分别复现精度、吞吐和显存，记录不可比条件 |
| Embodied Infra Bench 联调 | Fast-WAM 公开自测、GR00T 候选任务、私有验收程序、昇腾执行适配 | 验证双卡启动、超时回收、候选转交、权限隔离和独立复跑 |
| Embodied Infra Bench 发布 | 冻结题目与基线、正负例审计、首次 Agent 评测报告 | 数值与策略质量门槛完成标定，成绩可复核，失败轨迹可追溯 |
| 独立构建题 | 公开训练规格与自测、私有最小参考、独立复跑报告 | 无需安装项目训练包即可完成多卡更新、续训和策略重载。与框架优化题分组报告 |
| 后续研究 | RSI 留出实验 | 分别报告工具、经验与流程改动的收益和成本 |
| 后续 RL 对接 | GR00T 与 RLinf 的可选适配样例 | 先复现批量采样，再按选定算法验证更新，导回策略并复用 LIBERO 评测 |

### 5.2 交付内容

**常规训练**直接提供训练记录、可恢复检查点、导出模型和对应处理器配置。 运行评测后另附离线误差或分任务成功率、回合明细与环境配置。

**Training Benchmark** 提供实验计划、原生配置和命令、版本与资产清单、精度差异、续训记录和性能报告。汇总入口为 `results.csv`。

**Embodied Infra Bench** 公开版本化任务、初始工程、公开自测、评分规则和脱敏报告。私有评测端保管完整复测证据。下列内容按授权交付给任务提交者。

| 交付件 | 内容 | 使用方式 |
| --- | --- | --- |
| 训练工程 | 完整源码快照、最终配方、依赖锁定文件、启动入口、权重和数据版本清单 | 在干净环境恢复授权资产并重复运行。自定义算子和代码改动随工程交付 |
| 训练产物 | 完成训练时提供检查点、策略权重或模型、处理器与归一化统计，附适用范围 | 继续训练、导出或接入 LIBERO。仅做短程优化时标明检查点用途 |
| 效果报告 | 基线与候选的训练量、吞吐、峰值显存、曲线、任务效果、成本和验收结论 | 查看收益来自何处、哪些条件下有效、哪些检查尚未完成 |
| 复现记录 | 任务清单、环境、版本差异、试验记录、失败原因和回退版本 | 从指定版本重放开发试验，不包含隐藏验收数据、密钥或未授权资产 |

**优化失败时保留原工程，独立构建失败时交付诊断记录。** 若候选通过质量检查但没有稳定加速，报告实测差异。若预算不足以完成验收，只交付标有“待验收”的试验快照和待补项。平台内部另行沉淀经审核的 Skill、回归用例与流程版本，不自动公开用户代码和日志。
