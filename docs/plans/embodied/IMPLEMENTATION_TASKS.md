# 具身训练框架与 RSI · 开发任务表

[架构方案](EMBODIED_RSI.md) · [实验进展](STATUS.md) · [验收协议](ACCEPTANCE.md) · [模型与训练记录](hyper-embodied-training-plan.md)

**当前优先交付训练框架。** 首版完成独立安装、GR00T 与 OpenWAM-α 训练、多卡续训和导出重载。同步建设独立参考与 Judge。后续先优化和重构已有工程，再从规格生成独立训练系统。见[实施顺序](EMBODIED_RSI.md#release-plan)。

**进展口径**　依据 [HyperParallel 具身分支 bdd1f644](https://github.com/Cui-yshoho/hyper-parallel/tree/bdd1f64435cdf65f071bbc35e7bb2d8bcb3758c1) 的代码与历史记录。已有配方和短程验证不代表新仓完成迁移。待适配表示已有可复用组件，仍需接入具身任务。

**训练分工**　WorldTrainer 调度训练与参数更新，ModelRuntime 管理模型并调用原生前向，DataPipeline 独立负责数据供给。见[统一训练器设计](EMBODIED_RSI.md#unified-trainer)。

**模型安排**　优先复用模型发布方公开的训练代码、配方与权重。先迁移 GR00T 和 OpenWAM-α，保留 π0.5、Fast-WAM 用于迁移评测。新增模型优先接入 NVIDIA Cosmos。社区复现仅作技术参考。

<table>
<thead><tr><th>方向</th><th>任务项</th><th>任务子项</th><th>目前进展</th></tr></thead>
<tbody>
<tr>
<td rowspan="36"><strong>具身训练框架</strong></td>
<td rowspan="5"><strong>WorldTrainer · 训练调度</strong></td>
<td>统一训练入口</td>
<td><strong>待迁移</strong>　以 <a href="../../../hyper_parallel/trainer/vlm_trainer.py#L51-L91">VLMTrainer</a> 作回归参考，迁移 VLA、WM 和 WAM 共用的更新循环。</td>
</tr>
<tr>
<td>梯度累积与同步</td>
<td><strong>部分验证</strong>　<a href="groot-n17-recipe.md">GR00T 双卡</a>已做累积对照，待验证多分支损失缩放及同步时机。</td>
</tr>
<tr>
<td>反向与参数更新</td>
<td><strong>可复用</strong>　沿用<a href="../../../hyper_parallel/trainer/vlm_trainer.py#L296-L324">现有更新顺序</a>，按配方核对全局梯度裁剪，再统一调度参数与学习率更新。</td>
</tr>
<tr>
<td>断点与进度恢复</td>
<td><strong>部分验证</strong>　<a href="../../../scripts/verify_pi05_resume.py">π0.5</a> 有双卡续训记录，待按同一更新步关联模型、随机状态和采样位置。</td>
</tr>
<tr>
<td>多优化器调度</td>
<td><strong>后续扩展</strong>　先支持同一步更新。出现交替训练需求时，再增加独立更新频率与断点计数。</td>
</tr>
<tr>
<td rowspan="9"><strong><a href="EMBODIED_RSI.md#cosmos3-runtime">ModelRuntime · 模型运行管理</a></strong></td>
<td>权重加载与冻结</td>
<td><strong>可复用</strong>　沿用<a href="../../../hyper_parallel/models/embodied.py">模型构建逻辑</a>，登记模块、权重来源、设备和冻结范围，校验可训练参数。</td>
</tr>
<tr>
<td>设备放置与分片</td>
<td><strong>待适配</strong>　参考 <a href="https://github.com/ByteDance-Seed/VeOmni/blob/1f40c442474918929a753d3f94d62a3a74bf3dfb/veomni/models/seed_omni/omni_module_runtime.py#L475-L506">VeOmni 模块管理</a>，首版保留根分片，后续分支包装需核对前向钩子与参数归属。</td>
</tr>
<tr>
<td>优化器与参数组</td>
<td><strong>可复用</strong>　复用 <a href="../../../hyper_parallel/core/optimizer/optimizer.py#L47-L78">ChainedOptimizer</a> 和 <a href="../../../hyper_parallel/components/optim/lr_scheduler.py#L28-L51">MultiLRScheduler</a>，检查共享参数只更新一次。</td>
</tr>
<tr>
<td>在线条件编码</td>
<td><strong>待适配</strong>　复用<a href="../../../hyper_parallel/components/modules/condition.py">条件编码组件</a>管理冻结编码器与在线 VAE，命中有效离线特征时跳过对应编码。</td>
</tr>
<tr>
<td>原生前向与损失接口</td>
<td><strong>待适配</strong>　通过已分片模型调用原生前向，返回可反向的损失、归约方式、计数与日志。</td>
</tr>
<tr>
<td>VLA 动作监督</td>
<td><strong>待适配</strong>　复用<a href="../../../hyper_parallel/components/modules/policy.py">策略封装</a>和<a href="../../../hyper_parallel/components/losses/model_output.py">掩码损失</a>，核对全局有效动作计数。</td>
</tr>
<tr>
<td>WM 视频预测</td>
<td><strong>待开发</strong>　接入 <a href="https://github.com/NVIDIA/cosmos-framework/blob/b52271d822c7559a255a7874011e6a2e115735fc/cosmos_framework/trainer/pipelines/mot/executor.py#L2286-L2305">Cosmos 模态编码与加噪逻辑</a>，在动作条件视频任务中只监督视频。</td>
</tr>
<tr>
<td>WAM 联合目标</td>
<td><strong>部分验证</strong>　复用<a href="../../../hyper_parallel/components/modules/objective.py#L46-L61">原生联合损失</a>反向，分别记录视频与动作指标，防止重复加权。</td>
</tr>
<tr>
<td>模块状态保存与加载</td>
<td><strong>待适配</strong>　沿用<a href="../../../hyper_parallel/trainer/callbacks/checkpoint_callback.py#L312-L350">检查点回调</a>，补冻结权重版本，校验模块与采样状态属于同一步。</td>
</tr>
<tr>
<td rowspan="10"><strong><a href="EMBODIED_RSI.md#data-pipeline">DataPipeline · 数据供给</a></strong></td>
<td>LeRobot v3 读取</td>
<td><strong>可复用</strong>　<a href="../../../hyper_parallel/data/embodied/dataset.py">共用读取入口</a>已接入 LeRobot，待整理依赖版本。</td>
</tr>
<tr>
<td>原生数据适配</td>
<td><strong>部分验证</strong>　<a href="hyper-embodied-training-plan.md">Fast-WAM</a> 做过原生读取对照，待补 DROID 分任务窗口索引与原生读取回放。</td>
</tr>
<tr>
<td>多视角视频解码</td>
<td><strong>待适配</strong>　读取入口支持视频后端，<a href="../../../hyper_parallel/data/embodied/trajectory.py">轨迹变换</a>支持画面组合，待补逐相机时间与缺帧检查。</td>
</tr>
<tr>
<td>轨迹与动作对齐</td>
<td><strong>部分验证</strong>　<a href="../../../hyper_parallel/data/embodied/processor.py">处理器</a>支持帧偏移，待补动作坐标、夹爪方向转换与窗口边界检查。</td>
</tr>
<tr>
<td>采样与组批</td>
<td><strong>可复用</strong>　<a href="../../../hyper_parallel/data/batching/__init__.py">固定组批与整理接口</a>已有，待按任务、帧数和分辨率分桶，按 token 预算组批。</td>
</tr>
<tr>
<td>轨迹负载均衡</td>
<td><strong>待适配</strong>　复用<a href="../../../hyper_parallel/distributed_data/cost_model.py">成本回调</a>和<a href="../../../hyper_parallel/distributed_data/balancing_algorithm.py">双 Pack 均衡</a>，补窗口成本估算和<a href="../../../hyper_parallel/distributed_data/native_source.py#L344-L365">按分配结果直读</a>。</td>
</tr>
<tr>
<td>重叠帧复用</td>
<td><strong>待测量</strong>　先用 <a href="OPENWAM_CASE.md">OpenWAM-α</a> 统计相邻窗口重叠率和最慢卡取数等待，再决定是否缓存。</td>
</tr>
<tr>
<td>数据预取与传输</td>
<td><strong>待适配</strong>　已有<a href="../../../hyper_parallel/distributed_data/process_data.py">多进程加载</a>和<a href="../../../hyper_parallel/distributed_data/device_prefetch.py">设备预取</a>，待验证具身批次的重叠收益。</td>
</tr>
<tr>
<td>离线特征读取</td>
<td><strong>待开发</strong>　校验编码器版本、预处理配置和源帧。编码器参与训练时禁用缓存。</td>
</tr>
<tr>
<td>采样位置恢复</td>
<td><strong>待适配</strong>　按已消费的批次恢复，丢弃未消费预取，核对续训首批样本。</td>
</tr>
<tr>
<td rowspan="4"><strong>分布式训练</strong></td>
<td>分布式后端适配</td>
<td><strong>待开发</strong>　从<a href="../../../hyper_parallel/models/embodied.py">具身构建入口</a>分离设备网格、分片与同步配置，先接 HyperParallel。</td>
</tr>
<tr>
<td>HyperParallel FSDP2</td>
<td><strong>可复用</strong>　四套配方多卡采用根模块分片。当前原生入口要求数据并行度和分片度等于总进程数。</td>
</tr>
<tr>
<td>原生 PyTorch</td>
<td><strong>待开发</strong>　用同一份输入和权重建立对照，验证判题程序不依赖 Hyper 对象。</td>
</tr>
<tr>
<td>训练作业接口</td>
<td><strong>待开发</strong>　按<a href="EMBODIED_RSI.md#job-contract">作业接口</a>提供启动、恢复、参数映射和导出，供独立端复跑。</td>
</tr>
<tr>
<td rowspan="4"><strong>并行与通信优化</strong></td>
<td>异构子模型协同</td>
<td><strong>待适配</strong>　<a href="../../../hyper_parallel/distributed/_builder/fsdp_adapter.py">分片管理器</a>支持子模块分片，待接入主干与动作头，再评估独立设备组。</td>
</tr>
<tr>
<td>视频时空切分</td>
<td><strong>待适配</strong>　复用<a href="../../../hyper_parallel/core/context_parallel/context_parallel.py">上下文并行</a>，补同组共享窗口、时空位置和掩码切分。</td>
</tr>
<tr>
<td>混合注意力均衡</td>
<td><strong>待开发</strong>　按视频与动作的可见范围估算计算量，验证分卡后的梯度与通信量。</td>
</tr>
<tr>
<td>通信计算重叠</td>
<td><strong>待测量</strong>　先定位跨分支特征传输的等待，再设计异步通信调度。</td>
</tr>
<tr>
<td rowspan="4"><strong>模型评测</strong></td>
<td>策略导出与重载</td>
<td><strong>部分验证</strong>　GR00T、π0.5 有<a href="STATUS.md">历史导出记录</a>，待统一新仓格式与独立重载测试。</td>
</tr>
<tr>
<td>LIBERO 闭环</td>
<td><strong>部分验证</strong>　<a href="../../../hyper_parallel/evaluation/libero.py">评测入口</a>已接通，单回合结果不足以建立策略基线。</td>
</tr>
<tr>
<td>视频预测质量</td>
<td><strong>待开发</strong>　固定噪声与预测窗口，比较视频误差并检查动作条件是否生效。</td>
</tr>
<tr>
<td>动作预测质量</td>
<td><strong>待开发</strong>　按有效动作位统计误差，按模型区分动作表示与归一化规则。</td>
</tr>
<tr>
<td rowspan="8"><strong>Models</strong></td>
<td rowspan="2"><strong>首批迁移</strong></td>
<td>GR00T N1.7</td>
<td><strong>已有配方</strong>　<a href="../../../hyper_parallel/models/groot_n17/recipes/libero_spatial.yaml">Hyper 配方</a>已有短程验证。按 <a href="https://github.com/NVIDIA/Isaac-GR00T">NVIDIA 官方实现</a>核对训练语义，补独立 LeRobot 训练和多任务闭环。</td>
</tr>
<tr>
<td>OpenWAM-α</td>
<td><strong>已有配方</strong>　<a href="../../../hyper_parallel/models/openwam_alpha/recipes/libero.yaml">联合训练配方</a>已做缩小模型对照。按 <a href="https://github.com/OpenWAM-Official/OpenWAM">OpenWAM 官方实现</a>补完整权重多卡复测。</td>
</tr>
<tr>
<td rowspan="1"><strong>迁移评测</strong></td>
<td>Fast-WAM</td>
<td><strong>已有配方</strong>　<a href="../../../hyper_parallel/models/fastwam/recipes/libero_spatial.yaml">现有入口</a>验证过缩小模型与 VAE。核对<a href="https://github.com/yuantianyuan01/FastWAM">作者仓库</a>的权重与配置，流程冻结后评测迁移。</td>
</tr>
<tr>
<td rowspan="2"><strong>π 系列</strong></td>
<td>π0.5</td>
<td><strong>已有配方</strong>　以 <a href="https://github.com/Physical-Intelligence/openpi">官方 openpi</a> 为参考，保留<a href="../../../hyper_parallel/models/pi05/recipes/libero_spatial.yaml">现有 LeRobot 适配</a>及恢复测试，用于迁移评测。</td>
</tr>
<tr>
<td>π0.7</td>
<td><strong>暂不排期</strong>　已有<a href="https://www.pi.website/blog/pi07">官方介绍</a>。待确认官方开放训练代码与可用权重后，再评估接入。</td>
</tr>
<tr>
<td rowspan="3"><strong>NVIDIA Cosmos</strong></td>
<td>Cosmos-Predict2.5 · Bridge</td>
<td><strong>建议先接</strong>　按<a href="https://github.com/nvidia-cosmos/cosmos-predict2.5/blob/main/docs/post-training_video2world_action.md">动作条件视频配方</a>复跑 13 帧样例。首帧和 12 步动作作为条件，核对视频去噪损失后接入 Hyper。</td>
</tr>
<tr>
<td>Cosmos3-Nano · DROID</td>
<td><strong>建议后接</strong>　按<a href="https://github.com/NVIDIA/cosmos-framework/blob/main/docs/action_policy_droid_posttrain.md">DROID 策略配方</a>接入 LeRobot v3 数据，转换 DCP 权重，对齐视频、本体状态输入和关节动作输出。</td>
</tr>
<tr>
<td>Cosmos 昇腾适配</td>
<td><strong>待开发</strong>　先保留上游启动入口作参考，再适配算子和权重加载。单卡数值对齐后验证 FSDP2，长视频再测 CP。</td>
</tr>
<tr>
<td rowspan="4"><strong>公共工程</strong></td>
<td rowspan="4"><strong>建仓与发布</strong></td>
<td>独立建仓与安装包</td>
<td><strong>待开发</strong>　现有<a href="../../../setup.py">安装脚本</a>属于 Hyper，具身新仓需单独打包并拆分可选依赖。</td>
</tr>
<tr>
<td>CI 回归</td>
<td><strong>待开发</strong>　在不安装 RSI 的环境验证两套配方，覆盖 CPU 用例、昇腾多卡、续训与重载。</td>
</tr>
<tr>
<td>版本与兼容性</td>
<td><strong>待开发</strong>　按模型维护训练后端、硬件与依赖版本矩阵。</td>
</tr>
<tr>
<td>使用文档与社区</td>
<td><strong>待建设</strong>　将现有配方整理为入门示例，补充模型、题目贡献指南。</td>
</tr>
<tr>
<td rowspan="30"><strong>RSI Pipeline</strong></td>
<td rowspan="5"><strong>AI 入口与任务管理</strong></td>
<td>自然语言启动</td>
<td><strong>待开发</strong>　将用户需求转成模型、数据、资源和质量要求，按常规训练、优化或生成分派任务。</td>
</tr>
<tr>
<td>任务模板匹配</td>
<td><strong>待开发</strong>　只匹配人工审核版本，未覆盖的模型标为探索任务。</td>
</tr>
<tr>
<td>环境预检</td>
<td><strong>待开发</strong>　启动前检查权重、处理器、数据、依赖和可用设备。</td>
</tr>
<tr>
<td>作业调度</td>
<td><strong>待开发</strong>　支持断线查询、暂停、恢复、取消与重复提交检查。</td>
</tr>
<tr>
<td>预算控制</td>
<td><strong>待开发</strong>　分别控制搜索和验收时间，累计失败与超时占用的卡时。</td>
</tr>
<tr>
<td rowspan="4"><strong>性能诊断</strong></td>
<td>基线复跑</td>
<td><strong>部分验证</strong>　已有<a href="../../../scripts/smoke_groot_n17.py">单步脚本</a>，待补完整训练基线、版本匹配和自动复跑。</td>
</tr>
<tr>
<td>性能采集</td>
<td><strong>待适配</strong>　Hyper 训练循环有内存采集，拟接入<a href="EMBODIED_RSI.md">外部分析工具</a>并分开诊断与计时。</td>
</tr>
<tr>
<td>逐卡等待分析</td>
<td><strong>待开发</strong>　关联取数、解码、传输、视频编码和动作分支耗时。</td>
</tr>
<tr>
<td>计算与通信定位</td>
<td><strong>待适配</strong>　利用上游算子与通信分析结果，定位拖慢完整更新的阶段。</td>
</tr>
<tr>
<td rowspan="5"><strong>已有工程优化与重构</strong></td>
<td>优化计划</td>
<td><strong>待开发</strong>　按诊断证据生成假设，限定可修改范围与停止条件。</td>
</tr>
<tr>
<td>框架内优化</td>
<td><strong>待开发</strong>　在配方副本生成补丁，保留并核验题面指定的 Hyper 执行路径。</td>
</tr>
<tr>
<td>并行策略搜索</td>
<td><strong>待适配</strong>　复用<a href="../../../hyper_parallel/models/_transformers/model_builder.py">通用并行规划</a>，补具身模型布局约束与搜索流程。</td>
</tr>
<tr>
<td>离线仿真</td>
<td><strong>待适配</strong>　评估 HyperInfraRSI 仿真覆盖率，用昇腾实测校准耗时和显存。</td>
</tr>
<tr>
<td>开放重构</td>
<td><strong>待开发</strong>　从同一副本出发，允许替换训练循环、数据管线与后端，记录实际使用的组件。</td>
</tr>
<tr>
<td rowspan="4"><strong><a href="EMBODIED_RSI.md#generation">从规格自主生成</a></strong></td>
<td>任务规格解析</td>
<td><strong>后续开发</strong>　读取模型资产、样本计划、动作约定、更新规则和资源上限，检查规格是否完整。</td>
</tr>
<tr>
<td>初始工程生成</td>
<td><strong>后续开发</strong>　从空工作区生成数据读取、权重加载、前向和更新代码，跑通公开样例。</td>
</tr>
<tr>
<td>多卡训练与恢复</td>
<td><strong>后续开发</strong>　生成并行配置、同步、保存、恢复和导出逻辑，核对多卡更新。</td>
</tr>
<tr>
<td>独立构建与复跑</td>
<td><strong>后续开发</strong>　移除对原工作区和新仓训练包的依赖，按题面允许的库重建环境。</td>
</tr>
<tr>
<td rowspan="4"><strong>实验管理</strong></td>
<td>隔离试跑</td>
<td><strong>待开发</strong>　按试验创建工作区，隔离基线、候选和缓存。</td>
</tr>
<tr>
<td>公开自测</td>
<td><strong>待适配</strong>　将现有数值对照脚本封装成统一接口，先验正确性再计时。</td>
</tr>
<tr>
<td>失败回退</td>
<td><strong>待开发</strong>　异常时清理整组进程，回退候选快照并释放设备。</td>
</tr>
<tr>
<td>候选筛选与提交</td>
<td><strong>待开发</strong>　按开发集结果提名一个版本，提交独立端复测。</td>
</tr>
<tr>
<td rowspan="4"><strong>自进化</strong></td>
<td>试验归档</td>
<td><strong>待开发</strong>　按任务版本保存改动、收益、成本和失败条件。</td>
</tr>
<tr>
<td>Skill 提炼与审核</td>
<td><strong>待开发</strong>　把可复现经验整理为带反例的规则，人工审核后入库。</td>
</tr>
<tr>
<td>跨模型迁移</td>
<td><strong>已有方案</strong>　<a href="RESEARCH_QUESTIONS.md">对照设计</a>已明确，待在留出模型比较有无历史经验。</td>
</tr>
<tr>
<td>优化流程迭代</td>
<td><strong>已有方案</strong>　待版本化诊断与选优规则，在未参与筛选的新任务上复测。</td>
</tr>
<tr>
<td rowspan="4"><strong>工程交付</strong></td>
<td>源码与配方打包</td>
<td><strong>待开发</strong>　将最终源码、配置和自定义算子打包。</td>
</tr>
<tr>
<td>依赖锁定</td>
<td><strong>待开发</strong>　记录框架版本、模型资产清单和运行环境。</td>
</tr>
<tr>
<td>一键复跑</td>
<td><strong>待开发</strong>　用交付包和授权资产直接启动，无需再次调用 Agent。</td>
</tr>
<tr>
<td>性能与质量报告</td>
<td><strong>待开发</strong>　汇总吞吐、显存、成本和质量，区分探索结果与正式成绩。</td>
</tr>
<tr>
<td rowspan="19"><strong>Benchmark</strong></td>
<td rowspan="5"><strong>评测基础设施</strong></td>
<td>Harbor 接入</td>
<td><strong>已有方案</strong>　<a href="EMBODIED_RSI.md">任务结构</a>已设计，待实现题面、任务配置和验收入口。</td>
</tr>
<tr>
<td>昇腾多卡适配</td>
<td><strong>待适配</strong>　Hyper 有双卡训练记录，待验证 Harbor 设备映射与 HCCL 初始化。</td>
</tr>
<tr>
<td>Agent 接口</td>
<td><strong>待开发</strong>　接入自研 Pipeline 和外部 Agent，共用同一题面。</td>
</tr>
<tr>
<td>独立验收环境</td>
<td><strong>待开发</strong>　生成题不下发参考工程，隔离隐藏样本、判题程序与成绩写权限。</td>
</tr>
<tr>
<td>资源回收</td>
<td><strong>待开发</strong>　验证超时后进程清理和设备再次分配。</td>
</tr>
<tr>
<td rowspan="5"><strong>题库建设</strong></td>
<td>人工出题与审核</td>
<td><strong>已有草案</strong>　已有<a href="rsi-tasks/README.md">题目参考库</a>，待人工复核修改权限和训练语义。</td>
</tr>
<tr>
<td>冻结基线与质量门槛</td>
<td><strong>已有协议</strong>　<a href="ACCEPTANCE.md">验收协议</a>已写明要求，缺独立参考、闭环结果和容差标定。</td>
</tr>
<tr>
<td>算子级题目</td>
<td><strong>待建设</strong>　从实测热点选题，准备参考输出、梯度和计时样例。</td>
</tr>
<tr>
<td>模块级题目</td>
<td><strong>待建设</strong>　优先测量双相机读取，确认有优化空间后再定题。</td>
</tr>
<tr>
<td>端到端训练题</td>
<td><strong>已有草案</strong>　<a href="rsi-tasks/GR00T-DRAFT.md">GR00T 首题</a>待标定，OpenWAM-α 待补完整训练基线。</td>
</tr>
<tr>
<td rowspan="5"><strong>独立 Judge</strong></td>
<td>工作量核对</td>
<td><strong>待开发</strong>　检查每步全局样本、相机、源帧、有效动作和更新次数。</td>
</tr>
<tr>
<td>数值与负例检查</td>
<td><strong>已有设计</strong>　待注入错帧、掩码翻转、错误归约和漏更新，记录误拒与漏判。</td>
</tr>
<tr>
<td>训练效果验收</td>
<td><strong>待适配</strong>　复用 LIBERO 入口，补完整训练曲线和配对成功率检验。</td>
</tr>
<tr>
<td>端到端计时</td>
<td><strong>已有协议</strong>　待实现基线、候选、基线三次独立计时，取最慢卡。</td>
</tr>
<tr>
<td>评分与回传</td>
<td><strong>待开发</strong>　分开记录训练达标与加速收益，区分候选失败与环境异常。</td>
</tr>
<tr>
<td rowspan="4"><strong>对照评测</strong></td>
<td>Hyper 专项与开放重构</td>
<td><strong>已有方案</strong>　同配方、同预算，仅改变是否允许替换框架。</td>
</tr>
<tr>
<td>从规格生成工程</td>
<td><strong>已有方案</strong>　两组均从空工作区开始，仅改变是否提供 Hyper，比较达标率与卡时。</td>
</tr>
<tr>
<td>跨 Agent 成本对比</td>
<td><strong>待开发</strong>　统一记录首次达标卡时、总卡时、Token 与失败次数。</td>
</tr>
<tr>
<td>自改进能力评测</td>
<td><strong>已有方案</strong>　对照固定流程和逐代更新流程，计入规则更新成本。</td>
</tr>
</tbody>
</table>
