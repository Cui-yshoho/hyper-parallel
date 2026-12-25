# 具身训练框架与 RSI · 开发任务表

[文档首页](README.md) · [方案设计](DESIGN_NOTES.md) · [整体架构方案](EMBODIED_RSI.md) · [跨框架训练基准](TRAINING_BENCHMARK.md)

**首版交付一个 WorldTrainer、HyperParallel 与 PyTorch 两种 FSDP2 后端、GR00T N1.7 和 OpenWAM-α 两套配方。第二批已接入 π0.5 和 Fast-WAM。** 同步建设跨框架训练基准，准备 GR00T 的独立训练参考和判题程序。首题标定后再开展正式试验，独立生成工程安排在后续阶段。

新项目的[上手步骤与验证结果](../QUICKSTART.md)已更新。历史进展来自 [Hyper 分支](https://github.com/Cui-yshoho/hyper-parallel/tree/4143f9c0fa7da0aa7e66b703a7a1749c6701c949)与[验证记录](reference/STATUS.md)。历史验证仅适用于旧分支。新项目按[开发边界与实验基准](../AGENTS.md)独立记录结果。新仓按[代码目录](EMBODIED_RSI.md#layout)组织模型，首批模型无需专用 [Runtime](EMBODIED_RSI.md#model-runtime)。π0.5 和 Fast-WAM 留作迁移评测，待流程冻结后再开展 RSI 试验。当前正式评测题为 0 道。

**模型接入约定**　每个模型随代码提供 [AGENTS.md 和单步样例](EMBODIED_RSI.md#agent-ready)。开发者、Agent 与 CI 共用同一入口和输出格式。

<table>
<thead><tr><th>方向</th><th>任务项</th><th>任务子项</th><th>目前进展</th></tr></thead>
<tbody>
<tr>
<td rowspan="5"><strong>具身训练框架</strong></td>
<td><strong>Trainer</strong></td>
<td>构建 <a href="EMBODIED_RSI.md#unified-trainer">WorldTrainer</a> 与<a href="EMBODIED_RSI.md#backends">双后端</a></td>
<td><strong>已跑通</strong>　<a href="../src/embodied/trainer.py">WorldTrainer</a> 支持单卡、Torch 和 Hyper FSDP2，已验证双卡更新、同后端续训和 GR00T 梯度累积。</td>
</tr>
<tr>
<td><strong>DataPipeline</strong></td>
<td>接入轨迹读取、预处理与组批</td>
<td><strong>已接入</strong>　两套真实配方共用<a href="../src/embodied/data/loader.py">窗口采样</a>，记录轨迹编号和起始帧。待补齐相机逐帧回放记录。</td>
</tr>
<tr>
<td rowspan="2"><strong><a href="EMBODIED_RSI.md#evaluation">推理与评测</a></strong></td>
<td>核对 GR00T 导出前后的动作，接通 OpenWAM-α 离线预测</td>
<td><strong>部分验证</strong>　四套模型均已<a href="../src/embodied/evaluation/reload.py">重载</a>，π0.5 和 Fast-WAM 已验证<a href="../src/embodied/evaluation/predict.py">单窗口动作预测</a>。用固定观测核对 GR00T 动作还原和夹爪方向。将 OpenWAM-α 的动作与视频预测接入<a href="../src/embodied/evaluation/errors.py">误差统计</a>。</td>
</tr>
<tr>
<td>运行 GR00T 在 LIBERO Spatial 的多任务评测</td>
<td><strong>已有入口</strong>　已实现<a href="../src/embodied/models/groot_n17/libero.py">策略推理</a>和<a href="../src/embodied/evaluation/libero.py">回合统计</a>。补记初始状态和结束原因，配对复跑微调前后策略，报告各任务成功率与置信区间。</td>
</tr>
<tr>
<td><strong><a href="EMBODIED_RSI.md#rl-integration">RL 对接</a></strong></td>
<td>用 GR00T 导出策略对接 RLinf</td>
<td><strong>后续评估</strong>　闭环稳定后先核对批量采样与回合重置，再按算法补齐训练前向和采样记录。由 RLinf 更新策略，导回权重后复测 LIBERO。</td>
</tr>
<tr>
<td rowspan="6"><strong>Models</strong></td>
<td rowspan="2"><strong>VLA</strong></td>
<td><a href="https://github.com/NVIDIA/Isaac-GR00T">GR00T N1.7</a> · LIBERO Spatial 微调</td>
<td><strong>已接入</strong>　<a href="../src/embodied/models/groot_n17/AGENTS.md">新配方</a>已验证动作掩码计数、单卡和双卡续训。待完成微调并交付权重、处理器及原始依赖路径清单。</td>
</tr>
<tr>
<td><a href="https://github.com/Physical-Intelligence/openpi">π0.5</a> · LIBERO 微调与续训</td>
<td><strong>已接入</strong>　<a href="../src/embodied/models/pi05/AGENTS.md">π0.5 配方</a>已验证单卡、双后端更新、断点恢复与导出策略的离线预测。多任务闭环待测。</td>
</tr>
<tr>
<td><strong>WM</strong></td>
<td><a href="https://github.com/nvidia-cosmos/cosmos-predict2.5/blob/main/docs/post-training_video2world_action.md">Cosmos-Predict2.5</a> · Bridge 视频预测</td>
<td><strong>待接入</strong>　先复跑官方 13 帧样例，以首帧和 12 步动作为条件，在新仓对齐视频去噪损失。</td>
</tr>
<tr>
<td rowspan="3"><strong>WAM</strong></td>
<td><a href="https://github.com/OpenWAM-Official/OpenWAM">OpenWAM-α</a> · 双相机视频与动作联合训练</td>
<td><strong>已接入</strong>　<a href="../src/embodied/models/openwam_alpha/AGENTS.md">新配方</a>已验证完整权重、视频和动作联合更新、冻结参数抽检及双后端续训。</td>
</tr>
<tr>
<td><a href="https://github.com/yuantianyuan01/FastWAM">Fast-WAM</a> · 在线 VAE 联合训练</td>
<td><strong>已接入</strong>　<a href="../src/embodied/models/fastwam/AGENTS.md">Fast-WAM 配方</a>已用完整权重验证在线 VAE、文本编码、双后端联合训练和离线动作预测。多任务闭环待测。</td>
</tr>
<tr>
<td><a href="https://github.com/NVIDIA/cosmos-framework/blob/main/docs/action_policy_droid_posttrain.md">Cosmos3-Nano</a> · DROID 策略训练</td>
<td><strong>待接入</strong>　Bridge 跑通后接入 DROID，转换 DCP 权重，核对三路相机、初始状态及 32 步动作。</td>
</tr>
<tr>
<td rowspan="4"><strong>Agent 优化实验</strong></td>
<td><strong>任务与预算</strong></td>
<td>用通用 Coding Agent 启动 GR00T 试验</td>
<td><strong>待开发</strong>　人工审核任务与预算，脚本记录每次修改、失败原因和卡时。按需扩展任务服务。</td>
</tr>
<tr>
<td rowspan="2"><strong>试验与交付</strong></td>
<td>在 GR00T 配方副本上自动试跑与回退</td>
<td><strong>待开发</strong>　已有<a href="https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/scripts/smoke_groot_n17.py">单步检查脚本</a>。在授权副本复跑同一窗口，对比摘要与指标。失败时回退并计入卡时，预算用尽即停止。</td>
</tr>
<tr>
<td>打包候选工程并在干净环境复跑</td>
<td><strong>待开发</strong>　按<a href="EMBODIED_RSI.md#job-contract">作业接口</a>提交一个候选，附源码、依赖、配置和启动脚本。无需 Agent 即可复跑并取回验收报告。</td>
</tr>
<tr>
<td><strong>独立生成</strong></td>
<td>验证经验迁移，再评估从规格生成训练工程</td>
<td><strong>后续实验</strong>　逐项加入领域说明、诊断工具和审核后的经验，在 π0.5、Fast-WAM 比较达标率和首次达标卡时。另设<a href="EMBODIED_RSI.md#generation">独立生成</a>任务。</td>
</tr>
<tr>
<td rowspan="4"><strong>Benchmark</strong></td>
<td rowspan="2"><strong><a href="EMBODIED_RSI.md#training-benchmark">训练对照</a></strong></td>
<td>从同一份配置启动不同训练实现</td>
<td><strong>已有入口</strong>　GR00T、π0.5 对照 LeRobot，两套 WAM 对照官方脚本。两端独立处理原始数据，待实机核对配置。</td>
</tr>
<tr>
<td>实现精度对照、计时和报告归档</td>
<td><strong>CPU 自检通过</strong>　已检查误判用例、参数与 Adam 状态、计时窗口更新数。已增加<a href="../benchmarks/training/README.md#多卡梯度断点与收敛对照">多卡梯度、累积、断点和曲线对照</a>。外部原生训练精度、吞吐和峰值显存待标定。</td>
</tr>
<tr>
<td rowspan="2"><strong><a href="EMBODIED_RSI.md#rsi-benchmark">RSI 验收</a></strong></td>
<td>标定 GR00T 基线并制作 Harbor 任务包</td>
<td><strong>已有草案</strong>　审核<a href="reference/rsi-tasks/GR00T-DRAFT.md">题面</a>，用 LeRobot 独立训练核对 LIBERO 效果，冻结新项目未优化基线与质量门槛。在昇腾双卡验证启动、超时回收和工程转交。</td>
</tr>
<tr>
<td>实现独立 Judge 并复测端到端加速比</td>
<td><strong>已有<a href="reference/ACCEPTANCE.md">验收协议</a></strong>　用错帧、掩码翻转、错误归约和漏更新测试判题程序。依次复跑基线、候选和基线，训练量、收敛和 LIBERO 成功率达标后报告加速比与波动。</td>
</tr>
<tr>
<td rowspan="2"><strong>公共工程</strong></td>
<td rowspan="2"><strong>建仓与发布</strong></td>
<td>独立打包与 CI 回归（发布前）</td>
<td><strong>暂缓</strong>　现有<a href="https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/setup.py">安装脚本</a>属于 Hyper。按后端独立安装，运行单步样例并检查三份输出，回归续训与重载。Torch 测试环境不装 Hyper。</td>
</tr>
<tr>
<td>发布模型 AGENTS.md、单步样例与贡献指南</td>
<td><strong>待建设</strong>　先为 GR00T 和 OpenWAM-α 提供资产准备、运行命令与预期结果，注明硬件、依赖版本和评测步骤。</td>
</tr>
</tbody>
</table>
