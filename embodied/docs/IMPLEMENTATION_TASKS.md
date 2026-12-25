# 具身训练框架与 Embodied Infra Bench · 开发任务表

[文档首页](README.md) · [方案设计](DESIGN_NOTES.md) · [整体架构方案](EMBODIED_RSI.md) · [跨框架训练基准](TRAINING_BENCHMARK.md)

**工程交付**包括具身训练框架、Training Benchmark 和 Embodied Infra Bench。首题选用 GR00T N1.7 在 LIBERO Spatial 上的等效训练加速，当前 1 道候选题，正式题 0 道。[公开仓](EMBODIED_RSI.md#repositories)发布题面和自测，私有评测仓维护参考、隐藏测试与判题程序。首期沿用通用 Agent，参考 [Harbor 的任务格式](EMBODIED_RSI.md#harbor)，执行工具可以替换。

**RSI 研究**在首题完成标定后开展。π0.5 和 Fast-WAM 作为迁移评测的留出模型。常规训练与基准发布均无需等待研究结果。

当前进展以[新项目实测记录](../benchmarks/training/README.md#2026-12-25-昇腾实测)和[上手说明](../QUICKSTART.md)为准。[旧分支验证](reference/STATUS.md)仅供追溯。按[开发边界](../AGENTS.md)和[代码目录](EMBODIED_RSI.md#layout)独立记录改动与复跑条件。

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
<td rowspan="3"><strong><a href="EMBODIED_RSI.md#training-benchmark">Training Benchmark</a></strong></td>
<td><strong>原生框架对照</strong></td>
<td>核对四套配方的训练精度、在线吞吐与峰值显存</td>
<td><strong>已有入口，待标定</strong>　GR00T、π0.5 对照 LeRobot，两套 WAM 对照官方脚本。GR00T 在昇腾单卡与 LeRobot 独立读取数据的两步更新已对齐，另有<a href="../benchmarks/training/README.md#gr00t-留出验证">留出验证</a>。Fast-WAM 原生入口要求 CUDA。</td>
</tr>
<tr>
<td><strong>分布式回归</strong></td>
<td>核对梯度累积、断点恢复和逐步损失</td>
<td><strong>双卡已测</strong>　<a href="../benchmarks/training/README.md#2026-12-25-昇腾实测">四套配方</a>在指定模式下通过。已单卡复现 Conv3D 权重梯度波动，两套 WAM 的昇腾连续性对照默认开启确定性算法。</td>
</tr>
<tr>
<td><strong>独立参考</strong></td>
<td>按 GR00T 规格编写最小训练循环</td>
<td><strong>待开发</strong>　私有评测仓先用原生 PyTorch 独立组批、归约和更新。与 WorldTrainer、LeRobot 核对精度、吞吐和峰值显存，记录共用依赖。</td>
</tr>
<tr>
<td rowspan="6"><strong><a href="EMBODIED_RSI.md#rsi-benchmark">Embodied Infra Bench</a></strong></td>
<td><strong>公开仓</strong></td>
<td>发布 GR00T 题面、初始工程与公开自测</td>
<td><strong>已有<a href="reference/rsi-tasks/GR00T-DRAFT.md">草案</a></strong>　人工审核允许改动、资源预算、联网和计分规则。固定起始版本，提供单步自测与交付样例。</td>
</tr>
<tr>
<td><strong><a href="EMBODIED_RSI.md#generation">独立构建题</a></strong></td>
<td>发布无起始工程的训练规格，复跑 Agent 提交</td>
<td><strong>待设计</strong>　公开输入、更新规则和自测，不限定 PyTorch。在干净环境验收多卡更新、续训与策略重载，单列构建达标率、卡时和加速比。</td>
</tr>
<tr>
<td rowspan="2"><strong>执行与交接</strong></td>
<td>用通用 Codex 在昇腾双卡运行公开样例</td>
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
<td><strong>待建设</strong>　先为 GR00T 和 OpenWAM-α 提供资产准备、运行命令与预期结果，注明硬件、依赖版本和评测步骤。</td>
</tr>
</tbody>
</table>
