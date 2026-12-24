# 具身训练框架与 RSI · 开发任务表

[文档首页](README.md) · [方案设计](DESIGN_NOTES.md) · [整体架构方案](EMBODIED_RSI.md) · [跨框架训练基准](TRAINING_BENCHMARK.md)

**首版交付一个 WorldTrainer、HyperParallel 与 PyTorch 两种 FSDP2 后端、GR00T N1.7 和 OpenWAM-α 两套配方。** 同步建设跨框架训练基准，准备 GR00T 的独立训练参考和判题程序。首题标定后再开展正式试验，独立生成工程安排在后续阶段。

进展来自 [Hyper 分支](https://github.com/Cui-yshoho/hyper-parallel/tree/4143f9c0fa7da0aa7e66b703a7a1749c6701c949)与[验证记录](reference/STATUS.md)。历史验证仅适用于旧分支。新项目按[开发边界与实验基准](../AGENTS.md)独立记录结果。新仓按[代码目录](EMBODIED_RSI.md#layout)组织模型，首批模型无需专用 [Runtime](EMBODIED_RSI.md#model-runtime)。π0.5 和 Fast-WAM 留作迁移评测，待流程冻结后再开展 RSI 试验。当前正式评测题为 0 道。

**模型接入约定**　每个模型随代码提供 [AGENTS.md 和单步样例](EMBODIED_RSI.md#agent-ready)。开发者、Agent 与 CI 共用同一入口和输出格式。

<table>
<thead><tr><th>方向</th><th>任务项</th><th>任务子项</th><th>目前进展</th></tr></thead>
<tbody>
<tr>
<td rowspan="3"><strong>具身训练框架</strong></td>
<td><strong>Trainer</strong></td>
<td>构建 <a href="EMBODIED_RSI.md#unified-trainer">WorldTrainer</a> 与<a href="EMBODIED_RSI.md#backends">双后端</a></td>
<td><strong>待开发</strong>　参考 Hyper 的 <a href="https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/trainer/vlm_trainer.py#L264-L324">训练循环</a>和<a href="https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/embodied.py">模型构建逻辑</a>，验证单卡及两种 FSDP2 的梯度累积、参数更新和同后端<a href="https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/trainer/callbacks/checkpoint_callback.py#L312-L350">断点恢复</a>，输出<a href="EMBODIED_RSI.md#training-feedback">配置、逐步指标和运行摘要</a>。</td>
</tr>
<tr>
<td><strong>DataPipeline</strong></td>
<td>接入轨迹读取、预处理与组批</td>
<td><strong>待适配</strong>　已有 <a href="https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/data/embodied/dataset.py">LeRobot 读取入口</a>、<a href="https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/data/embodied/processor.py">模型处理器</a>和<a href="https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/data/batching/__init__.py">固定组批</a>。按模型名加载处理器，回放各路画面、动作与掩码。</td>
</tr>
<tr>
<td><strong>Evaluation</strong></td>
<td>导出并重载策略，评测动作和视频预测</td>
<td><strong>部分验证</strong>　已有 <a href="https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/evaluation/libero.py">LIBERO 入口</a>。待统一策略重载，按有效动作和目标视频帧分别统计误差。</td>
</tr>
<tr>
<td rowspan="6"><strong>Models</strong></td>
<td rowspan="2"><strong>VLA</strong></td>
<td><a href="https://github.com/NVIDIA/Isaac-GR00T">GR00T N1.7</a> · LIBERO Spatial 微调</td>
<td><strong>首批接入</strong>　<a href="https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/groot_n17/recipes/libero_spatial.yaml">现有配方</a>已验证单步更新和双卡续训。按<a href="EMBODIED_RSI.md#groot-integration">数据集元信息构建策略</a>，单步核对动作掩码和参数更新，完成微调和多任务闭环。</td>
</tr>
<tr>
<td><a href="https://github.com/Physical-Intelligence/openpi">π0.5</a> · LIBERO 微调与续训</td>
<td><strong>已有配方</strong>　<a href="https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/pi05/recipes/libero_spatial.yaml">现有配方</a>有<a href="https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/scripts/verify_pi05_resume.py">双卡恢复对照</a>。待接入训练与导出入口，补多任务评测。</td>
</tr>
<tr>
<td><strong>WM</strong></td>
<td><a href="https://github.com/nvidia-cosmos/cosmos-predict2.5/blob/main/docs/post-training_video2world_action.md">Cosmos-Predict2.5</a> · Bridge 视频预测</td>
<td><strong>待接入</strong>　先复跑官方 13 帧样例，以首帧和 12 步动作为条件，在新仓对齐视频去噪损失。</td>
</tr>
<tr>
<td rowspan="3"><strong>WAM</strong></td>
<td><a href="https://github.com/OpenWAM-Official/OpenWAM">OpenWAM-α</a> · 双相机视频与动作联合训练</td>
<td><strong>首批接入</strong>　<a href="https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/openwam_alpha/recipes/libero.yaml">现有配方</a>已完成 CPU 缩小模型对照。按<a href="EMBODIED_RSI.md#openwam-integration">原生加载顺序</a>恢复完整权重，单步检查冻结参数与两项损失，再复测多卡更新。</td>
</tr>
<tr>
<td><a href="https://github.com/yuantianyuan01/FastWAM">Fast-WAM</a> · 在线 VAE 联合训练</td>
<td><strong>已有配方</strong>　<a href="https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/fastwam/recipes/libero_spatial.yaml">缩小模型更新</a>与官方 VAE 编码已分别验证。待接入完整权重，跑通真实视频到动作预测的训练流程。</td>
</tr>
<tr>
<td><a href="https://github.com/NVIDIA/cosmos-framework/blob/main/docs/action_policy_droid_posttrain.md">Cosmos3-Nano</a> · DROID 策略训练</td>
<td><strong>待接入</strong>　Bridge 跑通后接入 DROID，转换 DCP 权重，核对三路相机、初始状态及 32 步动作。</td>
</tr>
<tr>
<td rowspan="4"><strong>RSI Pipeline</strong></td>
<td><strong>任务服务</strong></td>
<td>从 AI 会话或模型页启动 GR00T 作业</td>
<td><strong>待开发</strong>　将模型、数据、设备和截止时间写入任务单。按任务 ID 查询、取消或恢复，重复提交只启动一次。</td>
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
<td>从任务规格生成 GR00T 多卡微调工程</td>
<td><strong>后续开发</strong>　按<a href="EMBODIED_RSI.md#generation">生成方案</a>从空工作区构建训练程序。在未安装新仓训练包的环境完成更新、续训和策略导出。</td>
</tr>
<tr>
<td rowspan="4"><strong>Benchmark</strong></td>
<td rowspan="2"><strong><a href="EMBODIED_RSI.md#training-benchmark">训练对照</a></strong></td>
<td>从同一份配置启动不同训练实现</td>
<td><strong>已有方案</strong>　先接 Torch、Hyper 和 LeRobot，再接 OpenWAM 官方入口。生成原生配置和差异表，标出不支持的组合及原因。</td>
</tr>
<tr>
<td>实现精度对照、计时和报告归档</td>
<td><strong>待开发</strong>　核对 GR00T 动作掩码与 OpenWAM-α 视频、动作目标，重放输入检查梯度和更新。分别记录预加载、在线和缓存模式的吞吐、显存及复跑配置。</td>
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
