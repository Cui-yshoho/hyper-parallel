# 具身训练框架与 Embodied Infra Bench · 开发任务表

[文档首页](README.md) · [方案设计](DESIGN_NOTES.md) · [整体架构方案](EMBODIED_RSI.md) · [跨框架训练基准](TRAINING_BENCHMARK.md)

**工程交付**包括具身训练框架、Training Benchmark 和 Embodied Infra Bench。[Fast-WAM Training](../benchmarks/infra/fastwam-training/instruction.md) 已通过四步公开自测，GR00T 为候选题。正式验收由私有评测仓独立执行。

**RSI 研究**在标定后开展。只用未参与开发和调优的任务评价迁移收益。

进展依据[训练基准记录](../benchmarks/training/README.md)和[上手说明](../QUICKSTART.md)。[旧分支验证](reference/STATUS.md)仅供追溯。

**模型训练进展**　[九个任务](EMBODIED_RSI.md#models)均使用仓内训练前向和损失。π0.5 和 GR00T 已移除 LeRobot Policy 依赖，候选训练仅通过 LeRobot 读取轨迹。[解耦与性能复测](../benchmarks/training/MODELING.md)区分独立在线训练、共享输入回放和算子分析。

<table>
<thead><tr><th>方向</th><th>任务项</th><th>任务子项</th><th>目前进展</th></tr></thead>
<tbody>
<tr>
<td rowspan="6"><strong>具身训练框架</strong></td>
<td><strong>模型训练前向</strong></td>
<td>为仅支持推理的模型补齐可微前向、监督目标和损失</td>
<td><strong>已接入</strong>　Fast-WAM 直接执行联合前向。模型保留各自的监督范围、参数组和权重键，详见<a href="EMBODIED_RSI.md#trainable-model">实现边界</a>。</td>
</tr>
<tr>
<td><strong>Trainer</strong></td>
<td>整理 <a href="EMBODIED_RSI.md#unified-trainer">WorldTrainer</a> 更新与续训</td>
<td><strong>已跑通</strong>　π0.5 和 GR00T 已验证旧断点续训、Torch 与 HyperParallel 双卡逐层分片和重计算。π0.5 切换分片粒度有舍入差异，保留根分片默认值。</td>
</tr>
<tr>
<td><strong>DataPipeline</strong></td>
<td>接入轨迹读取、预处理与组批</td>
<td><strong>已接入</strong>　<a href="../src/embodied/data/loader.py">窗口加载</a>已有多进程预取和异步 H2D。已复测双进程预取，复跑时保持窗口、掩码与有效训练量一致。</td>
</tr>
<tr>
<td rowspan="2"><strong><a href="EMBODIED_RSI.md#evaluation">推理与评测</a></strong></td>
<td>核对 GR00T 动作，解除 WAM 闭环对 OpenWAM 的依赖</td>
<td><strong>部分验证</strong>　π0.5 和 GR00T 已核对仓内与 LeRobot 重载后的固定输入动作。后续替换<a href="../src/embodied/evaluation/wam_libero.py">闭环入口</a>的上游加载与去噪调度，对照固定观测的动作和配对回合。</td>
</tr>
<tr>
<td>运行 GR00T 在 LIBERO Spatial 的多任务评测</td>
<td><strong>已有对照</strong>　LeRobot 与 WorldTrainer 在同一配方下各成功 18/100，回合结果逐一相同。换配方后重新配对评测。</td>
</tr>
<tr>
<td><strong><a href="EMBODIED_RSI.md#rl-integration">RL 对接</a></strong></td>
<td>用 GR00T 导出策略对接 RLinf</td>
<td><strong>后续评估</strong>　闭环稳定后先核对批量采样与回合重置，再按算法补齐训练前向和采样记录。由 RLinf 更新策略，导回权重后复测 LIBERO。</td>
</tr>
<tr>
<td rowspan="9"><strong>Models</strong></td>
<td rowspan="2"><strong>VLA</strong></td>
<td><a href="https://github.com/NVIDIA/Isaac-GR00T">GR00T N1.7</a> · 动作头前向与掩码归约</td>
<td><strong>独立训练已验证</strong>　<a href="../src/embodied/models/groot_n17/model.py">仓内前向</a>组合视觉语言特征、状态和动作 DiT，按有效坐标归约。通过 LeRobot 独立训练、Isaac 输入回放各 100 步对照和断点续训、导出重载。</td>
</tr>
<tr>
<td><a href="https://github.com/Physical-Intelligence/openpi">π0.5</a> · 联合前向与动作监督</td>
<td><strong>独立训练已验证</strong>　<a href="../src/embodied/models/pi05/model.py">仓内前向</a>构造联合注意力、位置和速度目标。LeRobot 7 维独立训练和 OpenPI 32 维输入回放分别通过 100 步对照。已核对续训、重载和窗口 96 动作预测。</td>
</tr>
<tr>
<td rowspan="2"><strong>WM</strong></td>
<td><a href="../src/embodied/models/cosmos3_generator_edge/README.md">Cosmos3-Edge Generator</a> · 纯视频训练</td>
<td><strong>独立训练已验证</strong>　保留仓内视频流匹配前向和 Diffusers 组件。<a href="../benchmarks/training/VIDEO.md">Diffusers 100 步对照</a>、续训、重载和 9 帧生成通过。尚缺 NVIDIA 原生同配方对照。</td>
</tr>
<tr>
<td><a href="https://github.com/nvidia-cosmos/cosmos-predict2.5/blob/main/docs/post-training_video2world_action.md">Cosmos-Predict2.5</a> · Bridge 视频预测</td>
<td><strong>待接入</strong>　先复跑官方 13 帧样例，以首帧和 12 步动作为条件，在新仓对齐视频去噪损失。</td>
</tr>
<tr>
<td rowspan="4"><strong>WAM</strong></td>
<td><a href="https://github.com/OpenWAM-Official/OpenWAM">OpenWAM-α</a> · 双相机视频与动作联合训练</td>
<td><strong>独立训练已验证</strong>　<a href="../src/embodied/models/openwam_alpha/README.md">双专家</a>共享仓内 JointWAM 的加噪、掩码和分项损失。100 步官方对照、续训、重载通过。单卡吞吐低于参考端，后续需分解计时。</td>
</tr>
<tr>
<td><a href="https://github.com/yuantianyuan01/FastWAM">Fast-WAM</a> · 模型内联合前向与分项损失</td>
<td><strong>独立训练已验证</strong>　<a href="../src/embodied/models/fastwam/README.md">FastWAM.forward</a>直接执行双专家与状态投影。100 步逐步损失差为 0，续训、重载、窗口 96 动作预测通过。</td>
</tr>
<tr>
<td><a href="https://github.com/NVIDIA/cosmos-framework/blob/main/docs/action_policy_droid_posttrain.md">Cosmos3-Nano</a> · DROID 策略训练</td>
<td><strong>独立训练已验证</strong>　保留仓内双专家和 DROID 监督目标，增加条件帧与填充通道梯度检查。<a href="../benchmarks/training/README.md#nano-standalone">八卡对照、续训和 DCP 导出重载</a>已验证，共享执行器记录单列。</td>
</tr>
<tr>
<td><a href="../src/embodied/models/cosmos3_edge/model.py">Cosmos3-Edge</a> · OpenWAM 联合训练</td>
<td><strong>独立训练已验证</strong>　单系统网络复用 Diffusers 骨干与 JointWAM，保留独立动作投影和时间嵌入。100 步 OpenWAM 对照、三轮计时、续训和导出重载通过。</td>
</tr>
<tr>
<td><strong>视频理解</strong></td>
<td><a href="../benchmarks/training/REASONER.md">Edge / Nano Reasoner</a> · VideoPhy-2</td>
<td><strong>独立训练已验证</strong>　两个 Reasoner 在模型内执行回答词元监督。Edge 对照 NVIDIA，<a href="../benchmarks/training/VIDEO.md">Nano 对照 HF Qwen3-VL 和 NVIDIA 数据处理与调度</a>。两者的精度、计时、续训与重载已验证。Nano 默认通信配置曾超时，<a href="../benchmarks/training/README.md#modeling">续训复测</a>使用 HCCL HOST 模式。</td>
</tr>
<tr>
<td rowspan="3"><strong><a href="EMBODIED_RSI.md#training-benchmark">Training Benchmark</a></strong></td>
<td><strong>训练入口</strong></td>
<td>复用 WorldTrainer 单步样例，支持外部脚本</td>
<td><strong>部分实现</strong>　用现有采集工具记录各训练分支的梯度与更新。外部参考保持独立进程，逐步移除 Worker 对框架名称的限制。</td>
</tr>
<tr>
<td><strong>端到端</strong></td>
<td>独立取数并对照完整训练</td>
<td><strong>已复测</strong>　归档<a href="../benchmarks/training/README.md#modeling">九项训练与两组回放</a>，复核已有 DrivingSDK 对照。已定位 OpenWAM-α 编码器搬运及复数旋转耗时，按配置单独记录收益。保留各模型既有基线和验收范围。</td>
</tr>
<tr>
<td><strong>固定输入</strong></td>
<td>核对训练前向、损失与梯度路径</td>
<td><strong>Fast-WAM 已通过</strong>　按<a href="TRAINING_BENCHMARK.md#model-step">固定输入协议</a>核对两项损失、三个分支裁剪前梯度及 1,651 个训练张量的更新抽检。负例在损失不变时检出动作分支断梯度。</td>
</tr>
<tr>
<td rowspan="6"><strong><a href="EMBODIED_RSI.md#rsi-benchmark">Embodied Infra Bench</a></strong></td>
<td><strong>公开仓</strong></td>
<td>复跑 Fast-WAM 公开自测，审核 GR00T 题面</td>
<td><strong>四步自测通过</strong>　<a href="../benchmarks/infra/fastwam-training/instruction.md">Fast-WAM</a> 使用单卡 910C、8 小时预算。<a href="reference/rsi-tasks/GR00T-DRAFT.md">GR00T 草案</a>待审核。</td>
</tr>
<tr>
<td><strong><a href="EMBODIED_RSI.md#generation">独立构建题</a></strong></td>
<td>发布无起始工程的训练规格，复跑 Agent 提交</td>
<td><strong>待设计</strong>　公开输入、更新规则和自测，不限定 PyTorch。在干净环境验收多卡更新、续训与策略重载，单列构建达标率、卡时和加速比。</td>
</tr>
<tr>
<td rowspan="2"><strong>执行与交接</strong></td>
<td>按各题设备预算启动 Agent 并回收资源</td>
<td><strong>待联调</strong>　可复用 Harbor 容器和 Agent 启动器。补齐 NPU 分配、HCCL、网络限制、超时整组退出与设备回收。</td>
</tr>
<tr>
<td>关联解题轨迹与训练记录，转交候选工程</td>
<td><strong>待开发</strong>　沿用轨迹和文件交接格式，关联每次试跑、失败和卡时。验收端只接收声明的文件，脱离 Agent 和原工作区复跑。</td>
</tr>
<tr>
<td rowspan="2"><strong>私有评测仓</strong></td>
<td>标定 GR00T 基线和隐藏用例</td>
<td><strong>待标定</strong>　独立复跑 LeRobot，配对评估微调前后策略。冻结参考、容差、LIBERO 成功率门槛和计时波动范围。</td>
</tr>
<tr>
<td>实现独立 Judge，审计误判并复测加速比</td>
<td><strong>已有<a href="reference/ACCEPTANCE.md">协议</a></strong>　隔离候选进程和评分权限。用等价改名、错帧、错误归约和漏更新校验判题器。质量达标后按基线、候选、基线复测。</td>
</tr>
<tr>
<td><strong><a href="EMBODIED_RSI.md#research">RSI 研究</a></strong></td>
<td><strong>留出实验</strong></td>
<td>比较工具、经验和流程调整带来的收益</td>
<td><strong>首题标定后开展</strong>　以通用 Agent 为对照，逐项加入领域说明、诊断和经验。先比较留出任务达标率与首次达标卡时，再决定是否开展流程自改进实验。</td>
</tr>
<tr>
<td rowspan="2"><strong>公共工程</strong></td>
<td rowspan="2"><strong>建仓与发布</strong></td>
<td>独立打包与 CI 回归（发布前）</td>
<td><strong>暂缓</strong>　现有<a href="https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/setup.py">安装脚本</a>属于 Hyper。按后端独立安装，运行单步样例并检查三份输出，回归续训与重载。Torch 测试环境不装 Hyper。</td>
</tr>
<tr>
<td>发布模型 AGENTS.md、单步样例与贡献指南</td>
<td><strong>逐项补齐</strong>　标明模型前向、训练分支、冻结范围、复用组件及对应基线。沿用 WorldTrainer 最小样例。</td>
</tr>
</tbody>
</table>
