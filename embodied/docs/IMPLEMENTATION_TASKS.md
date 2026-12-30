# 具身训练框架与 Embodied Infra Bench · 开发任务表

[文档首页](README.md) · [方案设计](DESIGN_NOTES.md) · [整体架构方案](EMBODIED_RSI.md) · [跨框架训练基准](TRAINING_BENCHMARK.md)

**工程交付**包括具身训练框架、Training Benchmark 和 Embodied Infra Bench。[Fast-WAM Training](../benchmarks/infra/fastwam-training/instruction.md) 已提供题面与公开自测，GR00T 为候选题。正式验收由私有评测仓独立执行。

**RSI 研究**在标定后开展。只用未参与开发和调优的任务评价迁移收益。

进展依据[训练基准记录](../benchmarks/training/README.md)和[上手说明](../QUICKSTART.md)。[旧分支验证](reference/STATUS.md)仅供追溯。

**下一步**　先用 Fast-WAM 验证[同一个模型直接用 PyTorch 和 WorldTrainer 训练](EMBODIED_RSI.md#trainable-model)，再推广到其他任务。表中“独立训练已验证”指运行时已脱离对应上游训练入口，仍可复用声明的模型组件。脱离 WorldTrainer 的验证单独记录。

<table>
<thead><tr><th>方向</th><th>任务项</th><th>任务子项</th><th>目前进展</th></tr></thead>
<tbody>
<tr>
<td rowspan="6"><strong>具身训练框架</strong></td>
<td><strong>可训练模型</strong></td>
<td>提供不依赖 WorldTrainer 的 PyTorch 更新样例</td>
<td><strong>优先开发</strong>　从 Fast-WAM 开始，把联合前向和损失放入可直接调用的模型，保留冻结边界和权重键。按<a href="EMBODIED_RSI.md#models">各配方计划</a>逐个验收。</td>
</tr>
<tr>
<td><strong>Trainer</strong></td>
<td>整理 <a href="EMBODIED_RSI.md#unified-trainer">WorldTrainer</a> 更新与续训</td>
<td><strong>已跑通</strong>　已有分片、裁剪和更新。将模型默认值、资产校验与旧断点规则移回配方，回归参数组、学习率和续训。</td>
</tr>
<tr>
<td><strong>DataPipeline</strong></td>
<td>接入轨迹读取、预处理与组批</td>
<td><strong>已接入</strong>　<a href="../src/embodied/data/loader.py">窗口加载</a>已有多进程预取和异步 H2D。核对不同 worker 数下的相机帧序、掩码和恢复位置。</td>
</tr>
<tr>
<td rowspan="2"><strong><a href="EMBODIED_RSI.md#evaluation">推理与评测</a></strong></td>
<td>核对 GR00T 动作，解除 WAM 闭环对 OpenWAM 的依赖</td>
<td><strong>部分验证</strong>　保留已有重载和预测结果。替换<a href="../src/embodied/evaluation/wam_libero.py">闭环入口</a>的上游加载与去噪调度，对照固定观测的动作和配对回合。</td>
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
<td><a href="https://github.com/NVIDIA/Isaac-GR00T">GR00T N1.7</a> · LIBERO Spatial 微调</td>
<td><strong>独立训练已验证</strong>　<a href="../src/embodied/models/groot_n17/model.py">配方</a>直接构建数据集和 AdamW，保留策略与处理器。通过 LeRobot 独立训练、Isaac 输入回放各 100 步对照和断点续训、导出重载。</td>
</tr>
<tr>
<td><a href="https://github.com/Physical-Intelligence/openpi">π0.5</a> · LIBERO 微调与续训</td>
<td><strong>独立训练已验证</strong>　保留<a href="../src/embodied/models/pi05/model.py">策略与处理器</a>。LeRobot 7 维独立训练和 OpenPI 32 维输入回放分别通过 100 步对照。已核对断点、重载和窗口 96 动作预测。</td>
</tr>
<tr>
<td rowspan="2"><strong>WM</strong></td>
<td><a href="../src/embodied/models/cosmos3_generator_edge/README.md">Cosmos3-Edge Generator</a> · 纯视频训练</td>
<td><strong>独立训练已验证</strong>　<a href="../benchmarks/training/VIDEO.md">Diffusers 100 步对照</a>、续训和导出重载通过。三轮中位数 8.964 帧/秒。该结果只覆盖 Diffusers 训练循环。</td>
</tr>
<tr>
<td><a href="https://github.com/nvidia-cosmos/cosmos-predict2.5/blob/main/docs/post-training_video2world_action.md">Cosmos-Predict2.5</a> · Bridge 视频预测</td>
<td><strong>待接入</strong>　先复跑官方 13 帧样例，以首帧和 12 步动作为条件，在新仓对齐视频去噪损失。</td>
</tr>
<tr>
<td rowspan="4"><strong>WAM</strong></td>
<td><a href="https://github.com/OpenWAM-Official/OpenWAM">OpenWAM-α</a> · 双相机视频与动作联合训练</td>
<td><strong>独立训练已验证</strong>　<a href="../src/embodied/models/openwam_alpha/README.md">仓内双专家与流匹配</a>复用 Wan 编码器。续训、导出重载与<a href="../benchmarks/training/README.md#alpha-standalone">100 步官方对照</a>通过。三轮单卡吞吐中位数为 0.247 样本/秒。</td>
</tr>
<tr>
<td><a href="https://github.com/yuantianyuan01/FastWAM">Fast-WAM</a> · 在线 VAE 联合训练</td>
<td><strong>独立训练已验证</strong>　<a href="../src/embodied/models/fastwam/README.md">仓内双专家和 UMT5</a>复用 Diffusers VAE，已跑通训练、续训和导出重载。<a href="../benchmarks/training/README.md#fastwam-standalone">100 步官方对照</a>逐步损失差为 0，三轮单卡吞吐中位数为 0.518 样本/秒。</td>
</tr>
<tr>
<td><a href="https://github.com/NVIDIA/cosmos-framework/blob/main/docs/action_policy_droid_posttrain.md">Cosmos3-Nano</a> · DROID 策略训练</td>
<td><strong>独立训练已验证</strong>　仓内双专家通过标准训练入口运行。<a href="../benchmarks/training/README.md#nano-standalone">八卡 100 步对照</a>与 NVIDIA 逐步一致，三轮吞吐中位数 3.098 样本/秒。八卡续训和 DCP 导出重载通过，保留共享执行器记录。</td>
</tr>
<tr>
<td><a href="../src/embodied/models/cosmos3_edge/model.py">Cosmos3-Edge</a> · OpenWAM 联合训练</td>
<td><strong>独立训练已验证</strong>　Diffusers 骨干与仓内动作投影共享 α 的组批和联合损失。<a href="../benchmarks/training/README.md#edge-wam-standalone">100 步官方对照、三轮计时</a>、续训和导出重载通过。</td>
</tr>
<tr>
<td><strong>视频理解</strong></td>
<td><a href="../benchmarks/training/REASONER.md">Edge / Nano Reasoner</a> · VideoPhy-2</td>
<td><strong>独立训练已验证</strong>　Edge 对照 NVIDIA，<a href="../benchmarks/training/VIDEO.md">Nano 对照 HF Qwen3-VL 和 NVIDIA 数据处理与调度</a>。均完成 100 步精度核对、三轮计时、续训和导出重载。Nano 八卡吞吐为 3.326 条对话/秒。</td>
</tr>
<tr>
<td rowspan="3"><strong><a href="EMBODIED_RSI.md#training-benchmark">Training Benchmark</a></strong></td>
<td><strong>训练入口</strong></td>
<td>接入 PyTorch 最小样例和外部训练脚本</td>
<td><strong>待补齐</strong>　复用现有采集工具，在不导入 WorldTrainer 的进程中运行模型。逐步移除 Worker 对框架名称的限制。</td>
</tr>
<tr>
<td><strong>端到端</strong></td>
<td>独立取数并对照完整训练</td>
<td><strong>已有记录</strong>　保留 GR00T、WAM、视频问答与 Diffusers 文生视频基线。分别复跑各端数据处理，补 NVIDIA 同条件 T2V 对照。</td>
</tr>
<tr>
<td><strong>固定输入</strong></td>
<td>同一模型对照两条更新路径</td>
<td><strong>待验收</strong>　按<a href="TRAINING_BENCHMARK.md#model-step">固定输入协议</a>比较 PyTorch 与 WorldTrainer 的分项损失、梯度、参数和优化器状态，再回归官方或开源参考。</td>
</tr>
<tr>
<td rowspan="6"><strong><a href="EMBODIED_RSI.md#rsi-benchmark">Embodied Infra Bench</a></strong></td>
<td><strong>公开仓</strong></td>
<td>复跑 Fast-WAM 公开自测，审核 GR00T 题面</td>
<td><strong>已有入口</strong>　<a href="../benchmarks/infra/fastwam-training/instruction.md">Fast-WAM</a> 使用单卡 910C、8 小时预算。<a href="reference/rsi-tasks/GR00T-DRAFT.md">GR00T 草案</a>待审核。</td>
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
<td><strong>逐项补齐</strong>　按模型注明直接训练入口、允许复用的组件、资产、卡数及对应实测。沿用已有样例，按需拆分文件。</td>
</tr>
</tbody>
</table>
