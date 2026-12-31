# 具身模型与世界模型训练基准

[训练结果对比页](EmbodiedBench.html)（下载后用浏览器打开）。主表按任务对照参考实现、改造前和改造后的 WorldTrainer，可切换吞吐量、步时、显存和精度。点击“全部实验”查看官方回放和原先与 [DrivingSDK](drivingsdk/README.md) 匹配的三方记录。另见[训练性能记录](#training-performance-1228)和 [Fast-WAM 配置对照](#fastwam-performance)。GR00T 可切换 Isaac-GR00T 模型输入回放、LeRobot [8 卡 DDP](#groot-ddp-performance)和[单卡独立训练](#vla-standalone)。GR00T 的闭环成功率来自[独立的双端 DDP 实验](#groot-ddp)。最新结果见[模型解耦与性能复测](MODELING.md)，原始九项训练和两组输入回放见[仓内模型训练复测](#modeling)。

## 一条命令运行全部对照

在 `embodied/` 下使用 WorldTrainer 环境。默认串行运行 9 个任务、12 组参考实现与 WorldTrainer 的双端对照，无需配置 `SDK_WORK` 或安装 DrivingSDK。仅在显式传入 `--with-drivingsdk` 时追加第三方性能实测。

```bash
# 先查看命令计划。不会检查资产、启动训练或创建输出目录。
python -m benchmarks.training --dry-run
python -m benchmarks.training --with-drivingsdk --dry-run

# 全部双端对照，或选定一个任务加测 DrivingSDK
python -m benchmarks.training
python -m benchmarks.training --models cosmos3_generator_edge --with-drivingsdk --output outputs/edge-sdk
```

每组沿用原有精度检查和计时规则，参考端与 WorldTrainer 核对 100 步，性能预热 10 步、计时 50 步、独立重复 3 次。长期收敛和 LIBERO 仿真另行运行。启用 DrivingSDK 时，先验证双端结果，再对同配方独立测量补丁版。9 个任务各有一组匹配的第三方对照。DrivingSDK 只报告性能和 60 步损失差，不能据此认定精度通过。

| 任务 | 对照范围 | 首次准备 |
|---|---|---|
| `groot`、`pi05` | LeRobot 独立训练，另跑 Isaac-GR00T、OpenPI 输入回放（可加测 SDK） | [训练资产](../../QUICKSTART.md)、`LEROBOT_PI05_PATH`、`ISAAC_PYTHON`、`OPENPI_PYTHON` |
| `fastwam`、`openwam_alpha`、`cosmos3_edge` | FastWAM 或 OpenWAM 端到端对照（可加测 SDK） | 未打补丁的 `FASTWAM_ROOT`、`OPENWAM_ROOT`，沿用[常驻和预取配置](MODELING.md) |
| `cosmos3_nano` | NVIDIA DROID 八卡独立训练，另跑共享执行器（可加测 SDK） | [Nano 环境](../../src/embodied/models/cosmos3_nano/README.md)中的 `COSMOS_ROOT`、`COSMOS_CKPT`、`BASE_CHECKPOINT_PATH`、`WAN_VAE_PATH`、`DROID_ROOT` |
| `cosmos3_reasoner_edge`、`cosmos3_reasoner_nano`、`cosmos3_generator_edge` | NVIDIA 或 HF 视频训练（可加测 SDK），Nano 使用八卡 | [VideoPhy-2](REASONER.md) 的 `RAW`、Edge 参考仓 `COSMOS`，按[视频配方](VIDEO.md)准备对应依赖 |

路径均用绝对路径。设置 `ASSET_ROOT` 和所选任务需要的资产与参考环境。整套实验需八张可见 NPU，单卡实验取可见列表首卡。直接用 Python 启动一次，入口会为八卡任务启动分布式进程。

仅在加测时按 [DrivingSDK 说明](drivingsdk/README.md)准备 `SDK_WORK` 下对应的补丁工作树。Isaac 还需要 patcher，FastWAM 需要 v3 读取器。入口只检查和使用已有目录，不修改上游源码。

解释器按“模型名大写 + 角色”优先匹配，其次用通用的 `WORLD_PYTHON`、`REF_PYTHON`、`SDK_PYTHON`、`ISAAC_PYTHON` 或 `OPENPI_PYTHON`，未设置时用当前 Python。各环境独立安装依赖，启动器单独设置子进程的项目和补丁导入路径。例如可把以下设置保存到本机环境脚本。

```bash
export REF_PYTHON=/envs/lerobot/bin/python
export FASTWAM_REF_PYTHON=/envs/fastwam/bin/python
export FASTWAM_SDK_PYTHON=/envs/fastwam-sdk/bin/python
export COSMOS3_REASONER_NANO_WORLD_PYTHON=/envs/world-tf4/bin/python
```

默认输出到 `outputs/training/<时间戳>/`，也可用 `--output` 指定新目录。每组完成后自动刷新本次的 `EmbodiedBench.html` 和 `results.json`，保留各模型的 `run.log` 与原始证据。没有匹配第三方结果的表格会隐藏 DrivingSDK 列。面板只显示本次核验过的对照，不覆盖仓内历史面板。双端验证失败时跳过该组的补丁版。若仅第三方失败，已验证的双端数据仍会保留，`failures` 中的对应键以 `/drivingsdk` 结尾。其余组继续执行，有任何失败时最终返回非零状态。整轮无有效对照时只生成结果记录和日志。

基线按模型、训练任务、数据、并行方式和配置分别保存。开源参考端和 WorldTrainer 先在同一配方下核对输入、损失、梯度和参数更新。含动作输出的配方再分别导出两端策略，以同一批初态配对评测。更新正式基线时保留两端的原始记录及通过的检查范围。单侧调参结果单独归档。

| 当前对照 | 已有证据 | 基线状态 |
| --- | --- | --- |
| GR00T N1.7 · LIBERO Spatial · 8 卡 DDP | LeRobot 与 WorldTrainer 各训练 1,500 步，终点参数一致，100 对回合逐一相同，两端各成功 18 次 | 保留[双端基线](#groot-ddp)，结论限于该配方 |
| π0.5、Fast-WAM、OpenWAM-α、Cosmos3-Edge | 各有单卡 1,000 步独立训练对照。[长程策略结果](#libero-spatial-results)来自 WorldTrainer | 尚缺相同长程配方下的开源端策略对照 |
| [Cosmos3-Edge Reasoner · VideoPhy-2](REASONER.md) | 单卡三方视频问答 SFT，100 步精度对照和三轮各 60 步计时 | 独立实现与 NVIDIA 对齐，本轮三轮中位数 0.765 条对话/秒。保留原版首次偏差记录。DrivingSDK 仅供性能参考 |
| [Cosmos3-Edge Generator](VIDEO.md) · 文生视频 | Diffusers 单卡，100 步逐步一致，每段 9 帧。另测 DrivingSDK MoT 层适配 | 本轮三轮中位数 0.973 段/秒，8.761 帧/秒 |
| [Cosmos3-Nano Reasoner](VIDEO.md) · 视频问答 | Qwen3-VL 八卡，800 条对话、100 步逐步一致 | 参考端使用 NVIDIA 处理器和调度，DrivingSDK 采用相同的 PyTorch FSDP2 配方 |
| Cosmos3-Nano · DROID | [八卡独立训练](#nano-standalone)与 NVIDIA 逐步核对 100 步 | 保留[共享执行器](#nano-droid)历史结果与 DrivingSDK 性能参考 |
| Cosmos3-Nano · LIBERO Spatial | [动作策略微调](#nano-action)使用视频和动作联合监督，仿真器只执行动作 | 单侧诊断，不能用于更新 DROID 或纯视频基线 |

世界模型训练适配与性能优化按任务建立基线。纯视频预测核对视频窗口、条件帧、噪声、扩散时间、视频损失和参数更新，记录有效帧吞吐、步时和峰值显存，策略成功率不适用。面板将文生视频与视频问答、DROID 联合训练单独列出。

默认比较 **WorldTrainer 和外部训练实现**。从同一份原始数据分别构造训练样本，先检查输入和参数更新，再独立测量两套训练流程的在线吞吐与峰值显存。

| 模型 | 共用输入排查（--track reference） | 默认原生精度与性能对照 |
| --- | --- | --- |
| [GR00T N1.7](configs/native/groot.yaml) | LeRobot 的 [update_policy](https://github.com/huggingface/lerobot/blob/b07adcc5e3ce42c26a248236dbb3571f84c28c43/src/lerobot/scripts/lerobot_train.py#L181-L323)，仓内 GR00T 和参数分组 | LeRobot GR00T |
| [π0.5](configs/native/pi05.yaml) | LeRobot 的 update_policy，调用仓内 π0.5 | LeRobot π0.5 |
| [OpenWAM-α](configs/native/openwam_alpha.yaml) | [OpenWAMTrainer](https://github.com/OpenWAM-Official/OpenWAM/blob/74457862cd39f4f0147e99eced627931a5617ed1/openwam/train/openwam_trainer.py) 的优化器，仓内 JointWAM 前向，Accelerate 执行更新 | OpenWAM scripts/train.py |
| [Fast-WAM](configs/native/fastwam.yaml) | [Wan22Trainer](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/src/fastwam/trainer.py) 的训练模块选择，仓内 FastWAM 前向，Accelerate 执行更新 | FastWAM scripts/train.py |
| [Cosmos3-Edge](configs/native/cosmos3_edge.yaml) | 仓内单系统联合前向和 OpenWAM 优化器 | OpenWAM 的 Cosmos3-Edge 配方 |

默认使用 `--track native`。两边在独立进程中从原始数据开始，分别使用上游训练脚本和 WorldTrainer 的数据集、处理器与训练循环。GR00T 和 π0.5 的参考是开源 LeRobot。可选 `--track reference` 共用项目配方和数据处理，仅用于定位更新差异。两条路径的成绩分别归档。

<a id="modeling"></a>
## 仓内模型训练复测 · 2026-12-30

在 `35a1292b` 上改造[模型训练前向](../../docs/EMBODIED_RSI.md#models)。九项任务用 WorldTrainer 执行反向、裁剪和更新。每项先按原协议核对 100 步，均逐步通过，未放宽容差。另用 Isaac-GR00T 和 OpenPI 回放模型输入，单独计时。下表每格均按**参考端 / WorldTrainer** 排列。

| 训练任务 | 对照范围 | 吞吐（样本/秒） | 步时（毫秒） | 峰值（GiB/卡） |
| --- | --- | ---: | ---: | ---: |
| [Fast-WAM](#fastwam-standalone) | FastWAM · 双专家 | 0.523 / 0.522 | 1912.2 / 1914.7 | 56.97 / 56.97 |
| [OpenWAM-α](#alpha-standalone) | OpenWAM · 双专家 | 0.329 / 0.235 | 3035.9 / 4255.7 | 56.97 / 46.07 |
| [Edge WAM](#edge-wam-standalone) | OpenWAM · 单系统 | 1.289 / 1.238 | 775.6 / 808.1 | 15.32 / 15.32 |
| GR00T N1.7 | LeRobot · 独立取数 | 1.763 / 1.764 | 567.3 / 567.0 | 30.95 / 30.95 |
| π0.5 | LeRobot · 独立取数 | 2.209 / 2.153 | 452.8 / 464.5 | 22.48 / 22.48 |
| [Nano DROID](#nano-standalone) · 8 卡 | NVIDIA 原生训练步骤 | 2.426 / 3.107 | 3297.5 / 2575.0 | 30.20 / 25.03 |
| Edge Reasoner | NVIDIA · VideoPhy-2 | 0.700 / 0.765 | 1429.3 / 1307.4 | 34.60 / 34.51 |
| Nano Reasoner · 8 卡 | Qwen3-VL · VideoPhy-2 | 3.307 / 3.258 | 2418.8 / 2455.6 | 36.37 / 36.33 |
| Edge Generator | Diffusers · 文生视频 | 0.957 / 0.973 | 1044.9 / 1027.3 | 31.23 / 31.23 |
| GR00T N1.7 | Isaac-GR00T · 输入回放 | 2.732 / 2.619 | 366.0 / 381.8 | 30.95 / 30.95 |
| π0.5 | OpenPI · 输入回放 | 2.895 / 3.681 | 345.4 / 271.7 | 18.70 / 22.47 |

Ascend 910，除两个八卡任务外均为单卡。每端独立启动三次，每次预热 10 步、计时 50 步，取中位耗时和所有卡、所有轮次的最大分配显存。视频问答按对话计数，生成按 9 帧片段计数。输入回放从已准备的模型输入开始，吞吐不与原始数据训练横比。

- **LIBERO 单卡。** 五个配方的候选端重新训练，与本日归档的原生训练轨迹逐步比较。100 步最大绝对损失差均为 0，参数终点、冻结权重与梯度更新抽检通过。计时双端均复跑，其中 Fast-WAM 文本常驻、2 个读取进程、预取 1 批。计时沿用连续随机流，诊断逐步设种子。六次计时的 60 步损失在同一配方内逐步一致。OpenWAM-α 的候选端峰值少约 10.9 GiB，吞吐低约 29%，本轮没有分解瓶颈。
- **VLA 回放。** [GR00T 与 π0.5](#vla-standalone)重新采集输入并分别对照 Isaac-GR00T `83485ee4` 和 OpenPI `215abfb2`。各 100 步核对模型输入、损失、梯度与参数更新，另核对终点。π0.5 的 OpenPI 目标包含 32 维，LeRobot 目标只含 7 维。
- **视频与 DROID。** [Edge Generator](VIDEO.md)双端复跑。两个 [Reasoner](REASONER.md) 和 [DROID](#nano-standalone) 复跑候选端，复核归档参考端的逐步记录与计时，参考端与本轮候选端运行时间不同。DROID 对照 100 步 × 8 卡的输入、分项损失、范数和每卡 410 个参数的权重、梯度与 Adam 两阶矩摘要。Nano Reasoner 的参考使用 HF 骨干及 NVIDIA 数据处理和调度。Generator 参考范围仅为 Diffusers 组件的训练循环。
- **第三方性能。** [面板](EmbodiedBench.html)复核既有 DrivingSDK 记录。GR00T 与 π0.5 对应输入回放，DROID 对应历史共享执行器，Edge 与 Nano 的视频问答单独建档。DrivingSDK 的损失差用于提示可比范围。[Edge Generator 和 Nano Reasoner](VIDEO.md) 已补测单卡 MoT 层适配和八卡 Qwen3-VL。既有长程训练、策略成功率和旧架构计时保留在下文，本次没有复测闭环或长期收敛。

### Fast-WAM 单步与负例

两个独立进程读取第 0 条轨迹第 0 帧。视频损失 0.01136671、动作损失 0.02506908、总损失 0.03643578。视频输出头、动作输出头和状态投影的裁剪前梯度摘要一致，范数依次为 0.01138383、1.56012225、0.00620054。1,651 个训练张量的梯度、更新与 Adam 状态抽检一致，438 个冻结张量摘要一致。[负例](../../docs/TRAINING_BENCHMARK.md#model-step)只断开动作损失的梯度，检查器在前向损失相同时仍检出缺失分支。共用输入的 `fastwam_step` 单步更新对照也通过。另跑公开自测 `quick` 四步，三项损失与裁剪前范数最大相对误差均为 0。

按 [Fast-WAM 复跑说明](../../src/embodied/models/fastwam/README.md#复现训练对照)准备环境和资产。候选端在 `embodied/` 运行，`REF_PYTHON` 指向已安装上游实现的解释器，`OUT` 为新目录。

```bash
mkdir -p "$OUT"
sed 's/device: cuda/device: npu/' benchmarks/training/configs/native/fastwam.yaml > "$OUT/fastwam-one.yaml"
python -m benchmarks.training.accuracy "$OUT/fastwam-one.yaml" \
  --output "$OUT/fixed-fastwam" --reference-python "$REF_PYTHON" --steps 1
bash benchmarks/infra/fastwam-training/self_test.sh quick \
  --output "$OUT/public-quick" --reference-python "$REF_PYTHON"
```

### 独立环境、续训和重载

候选端使用 Python 3.12、PyTorch 2.10.0、torch_npu 2.10.0.post7，模块搜索路径不含上游训练仓。未安装 FastWAM、OpenWAM、Cosmos Framework、Isaac-GR00T、OpenPI 或 LeRobot 训练脚本。基础环境保留 LeRobot 数据与模型组件、Transformers 5.22.2 和 Diffusers 0.37.0。两个 Reasoner 使用 Transformers 4.57.1，Edge Generator 和 Edge WAM 使用 Diffusers `6ad35739`。

按各模型配方开启确定性算法，比较连续两次更新与首步保存后恢复至第二步的样本、损失、模型、优化器和随机状态，再检查导出重载。DROID 沿用同日相同模型与 Trainer 的[八卡续训和 DCP 重载记录](#nano-standalone)。Fast-WAM 和 π0.5 重载后在窗口 96 输出 32 × 7 和 50 × 7 的动作，分别仅有 14 步有效。Edge Generator 重载后生成 9 帧 192 × 320 的有限、非恒定 RGB 视频。

Nano Reasoner 另用 16 条对话、全局 batch 8 和 50 步学习率周期验证续训。默认通信配置下有两次独立启动在首步发生设备流同步超时，换卡后仍可复现。首步断点由默认配置保存，连续两步和从断点恢复的进程设置 `HCCL_OP_EXPANSION_MODE=HOST`。两次更新的损失分别为 0.36366475 和 0.39101368。连续训练与恢复训练的样本、损失、梯度范数、学习率、每卡 750 个模型张量、1,269 个优化器张量、参数组和随机状态均一致。重载 HF 导出后，全部 750 个权重张量与八卡断点对应分片逐元素一致。100 步精度和三轮计时均沿用原通信配置。超时根因尚未确定。

## 2026-12-28 训练精度基线

在 Ascend 910 上比较 WorldTrainer 与对应的外部实现。固定种子 42、初始模型和有效训练量。下面 7 组对照的前 100 步中，逐步总损失最大绝对差和有符号均差都为 0。各行的损失只在本行两端比较。训练窗口逐步变化，首末两点不能判断收敛。

| 模型 | 参考实现 | 对照范围 | 第 1 步损失 | 第 100 步损失 | 第 100 步参数 |
| --- | --- | --- | ---: | ---: | --- |
| GR00T N1.7 | [NVIDIA Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T/tree/83485ee431d67abd90f3d7032e917df368bef05f) | 共用模型输入，分别执行前反向和更新 | 1.351210 | 1.246036 | 1,030 个张量全部一致 |
| π0.5 | [Physical Intelligence OpenPI](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479) | 共用模型输入，32 维损失均值 | 0.324894 | 0.062583 | 812 个张量全部一致 |
| π0.5 | LeRobot b07adcc5 | 独立读数与训练，7 维损失均值 | 1.485070 | 0.263913 | 812 个张量全部一致 |
| Fast-WAM | FastWAM 7faa7110 | 独立读数与训练 | 0.025627 | 0.238981 | 2,089 个张量全部一致 |
| OpenWAM-α | OpenWAM 74457862 | 独立读数与训练 | 0.253058 | 0.587986 | 2,089 个张量全部一致 |
| Cosmos3-Edge | OpenWAM 74457862 单系统配方 | 独立读数与训练，视频和动作联合目标 | 0.388195 | 1.401147 | 760 个张量全部一致 |
| Cosmos3-Nano | NVIDIA Cosmos Framework b52271d8 | DROID 八卡，共用执行器，分别执行训练更新 | 26.365686 | 1.346688 | 每卡抽检 410 个参数分片，未比较全量参数 |

LIBERO Spatial 使用单卡 batch 1，从每个任务留出一条完整示范，训练窗口按固定种子无放回抽取。独立训练两侧分别读原始数据，核对窗口、输入、掩码、有效监督量、噪声、时间步和学习率。每步对每个可训练参数轮换抽检最多 32 个位置的梯度、更新前后权重、增量和 Adam 两阶矩。初始化、第 100 步及训练终点对每个具名参数做完整 SHA-256 校验，冻结参数须保持不变。π0.5 对 LeRobot、Fast-WAM 对 FastWAM、OpenWAM-α 和 Edge 对 OpenWAM 均完成了 1,000 步独立训练，逐步损失差为 0，第 1,000 步全量参数一致。Edge 原先按模型注册顺序裁剪梯度，改为 OpenWAM 的动作分支优先顺序后，首步梯度差异和第 10 步起的损失偏差均消失。

OpenPI 与 Isaac-GR00T 分别在独立环境加载原始权重。参考侧使用官方模型，按约定的冻结范围、AdamW 参数组、恒定学习率和梯度裁剪执行更新。两端共用已处理的 LIBERO 输入，覆盖模型计算和训练更新，未独立复现两套官方数据处理和完整训练脚本。OpenPI 复用已处理的图像、动作、噪声和时间步，关闭二次图像增强。Isaac-GR00T 独立采样噪声和时间步，关闭仅适用 CUDA 的 Conv3d 布局优化。官方模式分别通过 `--set model_args.loss_reduction=openpi` 和 `--set model_args.numerics=isaac` 选择。后者保留 Transformers 4.57 的 FP32 位置编码加法、插值坐标和动作噪声采样方式。两个模型的默认设置仍复现原 LeRobot 配方。

独立训练按以下方式运行。在 [Fast-WAM 计划](configs/native/fastwam.yaml)副本中将设备设成 `npu`。训练过程中每次读取候选侧新记录，与已完成的上游记录逐步核对，首次不一致即停止。摘要哈希只能判断相等性，因此 `--trajectory` 固定零容差。需要估算误差大小时使用保留完整数值的短步诊断。

```bash
python -m benchmarks.training.accuracy benchmarks/training/configs/native/cosmos3_edge.yaml \
  --trajectory --steps 100 --timeout 7200 --output outputs/edge-100
python -m benchmarks.training.trajectory_check outputs/edge-100
python -m benchmarks.training.cosmos3_nano --accuracy --accuracy-steps 100 --output outputs/droid-100
```

共用模型输入时先用 WorldTrainer 环境采集，再用对应官方仓库的独立 Python 环境复跑。两个环境都要能导入本项目并访问同一输出目录和 `ASSET_ROOT`。本轮 OpenPI 使用 Transformers 4.53.2 和上游 `transformers_replace` 覆盖文件，Isaac-GR00T 使用 Transformers 4.57.3 和 Diffusers 0.35.1。按各自仓库安装依赖，避免相互替换 Transformers。以下两个对照各自使用新的目录。

```bash
python -m benchmarks.training.official capture --model openpi --steps 100 --output outputs/pi-official
"$OPENPI_PYTHON" -m benchmarks.training.official compare --output outputs/pi-official
python -m benchmarks.training.official capture --model isaac --steps 100 --output outputs/gr-official
"$ISAAC_PYTHON" -m benchmarks.training.official compare --output outputs/gr-official
```

以上记录只验证对应配方的训练数值。性能另行计时，长期收敛和闭环成功率单独评估。Edge 对应 OpenWAM 的联合训练配方。Nano 对应 NVIDIA 执行器的 DROID 配方，未覆盖独立纯视频训练。

<a id="training-performance-1228"></a>

## 2026-12-28 训练性能

基于 `d05485f3` 和本轮计时适配。环境为 Ascend 910、CANN 9.1.0、PyTorch 2.10.0、torch-npu 2.10.0.post7。参考端版本见上方精度表。每组通过 100 步零容差精度检查后，从原始权重分别启动 3 个独立进程，每轮预热 10 步、计时 50 步。单卡全局 batch 1，Nano 八卡全局 batch 8。计时不含初始化、导出、权重摘要和仿真。

每格按**参考端 / WorldTrainer** 排列。吞吐和平均步时取三轮中位数，显存取各轮、各卡的最大分配峰值。吞吐变化按 WorldTrainer 中位数除以参考端中位数后减 1 计算。各行的训练目标或数据管线有差异，只比较同行两端。多组实验在同一台机器的不同卡上并发执行，共享主机和存储。小幅差异需在独占环境复测。

| 模型与参考端 | 计时范围 | 吞吐（样本/秒） | 吞吐变化 | 步时（ms） | 显存（GiB/卡） |
| --- | --- | ---: | ---: | ---: | ---: |
| GR00T N1.7 · Isaac-GR00T | 模型输入回放 | 2.515 / 2.469 | -1.8% | 397.6 / 405.0 | 30.952 / 30.952 |
| π0.5 · OpenPI | 模型输入回放 | 2.891 / 3.551 | +22.9% | 345.9 / 281.6 | 18.700 / 22.475 |
| π0.5 · LeRobot | 独立在线 | 2.239 / 2.087 | -6.8% | 446.7 / 479.1 | 22.476 / 22.476 |
| Fast-WAM · FastWAM | 独立在线 | 0.517 / 0.318 | -38.6% | 1935.1 / 3149.3 | 56.968 / 46.387 |
| OpenWAM-α · OpenWAM | 独立在线 | 0.334 / 0.229 | -31.6% | 2992.0 / 4375.5 | 56.971 / 46.062 |
| Cosmos3-Edge · OpenWAM | 独立在线 | 1.367 / 1.233 | -9.8% | 731.7 / 811.1 | 15.316 / 15.324 |
| Cosmos3-Nano · NVIDIA Cosmos Framework | 共享执行器在线 | 2.426 / 2.436 | +0.4% | 3297.5 / 3284.0 | 30.200 / 30.232 |

Fast-WAM 和 OpenWAM-α 的吞吐差距最大，WorldTrainer 分别少用 10.58 和 10.91 GiB 峰值显存。汇总三轮各 50 步的 WorldTrainer 日志，`sum(data_wait_ms) / sum(step_time_ms)` 分别为 43.0% 和 35.9%。该计时包含取数和组批时的主机等待，也可能包含设备同步。参考端缺少相同分段统计，尚不能据此归因两端的吞吐差距。

新版 WorldTrainer 在 `batch_prepare_host_ms` 内另记文本编码器及 VAE 的搬入和卸载调用耗时，例如 `text_encoder_to_device_host_ms` 和 `vae_to_cpu_host_ms`。两次搬运间的条件处理记为 `conditioning_host_ms`。每步按微批求和，多卡在 `data_by_rank` 保留各卡结果，顶层按字段取最大值。分项已包含在组批时间内，不要重复累加。这些主机时间可能包含等待先前设备工作的时间，未额外同步设备，不能直接推算传输带宽或常驻收益。

- **官方模型输入回放**。GR00T 和 π0.5 使用前 60 个已核对的 CPU 批次，包含主机到 NPU 传输、前反向、裁剪和 AdamW 更新，排除读盘、解码和预处理。每步检查损失，计时后对照末步梯度、参数和 Adam 两阶矩抽样摘要。OpenPI 的 32 维目标与 LeRobot 的 7 维目标分开记录。
- **独立在线训练**。两端使用各自的数据管线，读取精度实验前 60 个 Spatial 窗口。核对每轮窗口、有效监督量和两端逐步损失。OpenWAM 每步重设随机种子，WorldTrainer 计时路径对齐后复测。Fast-WAM 两端计时均沿用连续随机数流，和逐步重设种子的精度实验分别核验。
- **Nano DROID**。两端共用 NVIDIA Cosmos Framework 执行器，计入在线取数、视频编码、训练更新和通信。吞吐按 400 个样本除以最慢卡的完整窗口耗时计算。复核 8 卡各 100 步输入和更新记录、初始化频率及各轮监督量。该记录不覆盖纯视频预测。

### DrivingSDK 补丁版对照

[DrivingSDK 复跑说明](drivingsdk/README.md)列出对应补丁和测试条件。主表仅并列展示同一组对照的结果。GR00T 和 π0.5 的官方输入回放、Nano 的共享执行器对照见“全部实验”。

### 复跑与更新面板

先完成上节的精度对照。官方模型计时在各自环境中执行，每个命令只跑一轮。以下示例沿用上节的输出目录，两次调用分别使用对应的官方 Python。WorldTrainer 使用当前环境。

```bash
set -e
time_official_model() {
  local capture="$1" upstream="$2" output="$3"
  mkdir -p "$output"
  ln -s "$(realpath "$capture")" "$output/accuracy"
  for repeat in 0 1 2; do
    "$upstream" -m benchmarks.training.official_perf --capture "$capture" --output "$output" \
      --side reference --repeat "$repeat"
    python -m benchmarks.training.official_perf --capture "$capture" --output "$output" \
      --side worldtrainer --repeat "$repeat"
  done
}
time_official_model outputs/gr-official "$ISAAC_PYTHON" outputs/gr-replay
time_official_model outputs/pi-official "$OPENPI_PYTHON" outputs/pi-replay
```

独立训练以 Edge 为例。将计划替换为 π0.5、Fast-WAM 或 OpenWAM-α 时，对应的精度记录也要一起替换。Nano 在同一命令内完成精度检查和计时。面板从原始记录重算结果，`--merge` 保留模板中未指定的历史对照及其日期。

```bash
mkdir -p outputs/edge-bench
ln -s "$(realpath outputs/edge-100)" outputs/edge-bench/accuracy
python -m benchmarks.training.runner benchmarks/training/configs/native/cosmos3_edge.yaml \
  --spatial --output outputs/edge-bench/performance
python -m benchmarks.training.cosmos3_nano --accuracy-steps 100 --output outputs/droid-bench
python -m benchmarks.training.panel --merge --source "$(git rev-parse --short HEAD)" \
  --output outputs/EmbodiedBench.html outputs/gr-replay outputs/pi-replay outputs/edge-bench outputs/droid-bench
```

<a id="nano-standalone"></a>
### Cosmos3-Nano 独立 DROID 训练 · 2026-12-30

使用[独立配方](../../src/embodied/models/cosmos3_nano/README.md)和 [NVIDIA b52271d8](https://github.com/NVIDIA/cosmos-framework/tree/b52271d822c7559a255a7874011e6a2e115735fc) 的 DROID 实现。保留 12 月 28 日原生参考端的逐卡记录与计时，候选端改为仓内数据处理、双专家、分片与优化器。在无 Cosmos Framework 包或源码的环境中使用 PyTorch 2.10.0、torch-npu 2.10.0.post7、LeRobot Dataset、Diffusers Wan2.2 编码器和 HF 分词器。

在 8 张 Ascend 910 上使用 PyTorch FSDP2、全局 batch 8、种子 42 和确定性算法。沿用 27 条轨迹的数据切片，每卡每步一组三相机视频、提示和 32 步动作目标。第 1、100 步总损失为 26.365686、1.346688。对照 800 组输入及每步每卡 410 个可训练参数分片，共核验 328,000 组梯度、权重和 Adam 两阶矩抽样。总损失、分项损失、梯度范数及全部抽样均逐步一致，绝对和相对容差均为 0。此检查不覆盖完整权重的跨框架逐元素比较、长期收敛或策略成功率。

排查中，Wan 的 4 帧默认分块、旋转频率和扩散强度的计算设备、投影前的填充位、动作投影的梯度累加方式都会影响结果。最终采用 1、24、8 帧编码，保留填充位参与投影并在注意力中隔离，按原配方在设备上计算频率与时间偏移，使用 PyTorch grouped_mm。两端使用相同的基座 DCP，独立初始化动作投影与模态嵌入。

每轮从同一基座启动，预热 10 步后计时 50 步。每卡计入原始数据解码、VAE 编码、梯度规约、裁剪和模型更新。800 份精度记录与三轮计时分开采集。每轮核实各卡更新计数从 10 到 60，核对 400 个样本的帧数、像素数、动作步数和提示长度。以最慢卡的窗口耗时计算吞吐，峰值分配显存取全部卡与轮次的最大值。

| 实现 | 三轮 50 步耗时（秒） | 样本/秒 | 毫秒/步 | GiB/卡 |
|---|---|---:|---:|---:|
| NVIDIA 原生训练步骤 · 12 月 28 日 | 164.874、167.311、158.867 | 2.426 | 3297.5 | 30.200 |
| WorldTrainer 独立训练 · 12 月 30 日 | 126.766、129.132、131.457 | 3.098 | 2582.6 | 25.030 |

本次中位吞吐较历史参考高 27.7%，每卡峰值低 5.170 GiB。两端硬件型号、PyTorch、DCP 元数据、初始化频率及训练量一致。运行时间不同，节点有并行作业，不能把差值直接归因于某个优化。面板保留原有[共享执行器及 DrivingSDK 记录](#training-performance-1228)，不将其作为本轮独立候选的复测。

另用常规入口开启确定性算法，对比连续两步与第 1 步保存后重启进程再训练一步。各卡 807 个模型张量、1,640 个优化器状态张量（包含 EMA）、参数组、随机状态、逐步损失、梯度范数和窗口编号均一致。另起八卡进程、更换初始化种子后重载导出的 DCP，逐元素核对每卡全部 807 个张量和两组频率签名。导出是本项目 DROID 训练权重，不包含视觉问答头或独立的仿真部署包。

[复跑说明](../../src/embodied/models/cosmos3_nano/README.md)中，`--standalone-python` 指定独立候选端，参考端保留自己的源码目录与依赖。共享执行器仍可用原命令复现。

<a id="vla-standalone"></a>
### GR00T 和 π0.5 独立训练 · 2026-12-30

在 `9695c2f6` 上共用仓内 [LIBERO 动作窗口](../../src/embodied/data/libero.py)。候选环境复用 LeRobot `b07adcc5` 的数据集、策略与处理器，不含 LeRobot 训练脚本、Isaac-GR00T 或 OpenPI。GR00T 配方直接创建 PyTorch AdamW，沿用策略的衰减分组和图像统计。参考进程使用各自原生环境。复跑见 [GR00T](../../src/embodied/models/groot_n17/README.md#复现训练对照)、[π0.5](../../src/embodied/models/pi05/README.md#复现训练对照) 和上方回放计时命令。

| 任务 | 对照范围 | 样本/秒，参考 / 本项目 | 本项目相对吞吐 | 毫秒/步，参考 / 本项目 | 峰值 GiB，参考 / 本项目 |
|---|---|---:|---:|---:|---:|
| GR00T · LeRobot | 独立在线 | 1.739 / 1.700 | −2.2% | 575.1 / 588.2 | 30.953 / 30.949 |
| GR00T · Isaac-GR00T `83485ee4` | 模型输入回放 | 2.562 / 2.522 | −1.6% | 390.3 / 396.5 | 30.952 / 30.952 |
| π0.5 · LeRobot，7 维 | 独立在线 | 2.228 / 2.145 | −3.7% | 448.8 / 466.2 | 22.476 / 22.476 |
| π0.5 · OpenPI `215abfb2`，32 维 | 模型输入回放 | 2.856 / 3.545 | +24.1% | 350.1 / 282.1 | 18.700 / 22.475 |

- 单卡 Ascend 910、全局 batch 1、种子 42、受控学习率。四组均通过 100 步零容差更新抽检和终点全量参数检查。GR00T 独立在线首末步损失 1.351250 和 1.334174，π0.5 为 1.485070 和 0.263913。训练数值一致不代表长期收敛或策略成功率。
- 各侧独立启动三轮，预热 10 步、计时 50 步，报告中位数与最大已分配显存。独立在线的每轮 60 步损失也与精度轨迹的相应窗口一致。回放只比较已处理输入之后的执行，面板的 DrivingSDK 保留原回放数据，已重新核验输入摘要、权重和采样计划。不同实验可能共享主机和存储。
- 分别连续训练两步，并从第一步保存的断点恢复到第二步。模型、Adam 两阶矩、参数组和随机状态逐项相同。GR00T 与 π0.5 导出后均严格重载，π0.5 在窗口 96 预测 50 步动作，14 步有效。本次未复测闭环。

<a id="edge-wam-standalone"></a>
### Cosmos3-Edge 联合训练独立实现 · 2026-12-30

[本配方](../../src/embodied/models/cosmos3_edge/README.md)在 OpenWAM-LIBERO 上训练视频与动作，与 VideoPhy-2 视频问答、纯视频生成分别记录。参考端为 OpenWAM `74457862`，候选端使用 Diffusers `6ad35739`、Transformers 5.22.2 和仓内动作投影、共享注意力与流匹配。两端均从相同基座独立构建条件和动作头，使用下方 α 的单卡精度和计时协议。

| 端到端在线训练 | 三轮各 50 步耗时（秒） | 样本/秒 | 毫秒/步 | 峰值 GiB |
|---|---|---:|---:|---:|
| OpenWAM | 40.545 / 37.729 / 38.262 | 1.307 | 765.2 | 15.316 |
| WorldTrainer | 42.650 / 45.532 / 43.190 | 1.158 | 863.8 | 15.324 |

新版 Diffusers 将 Wan VAE 归一化提升到 FP32，首次测试在第 1 步的输入潜变量处停止。按参考端 0.37.0 的输入精度归一化后，100 步轨迹、305 个可训练参数的梯度与更新抽样、终点参数通过零容差检查。总损失最大绝对差为 0，六次计时各自的 60 步损失完全复现。与 α 使用同一对可读窗口单独检查第 1 步断点续训，760 个模型张量、915 个优化器张量、参数组和随机状态均一致，导出重载与全部权重核对通过。未复测策略成功率。

<a id="alpha-standalone"></a>
### OpenWAM-α 独立训练 · 2026-12-30

[训练配方与复跑命令](../../src/embodied/models/openwam_alpha/README.md)使用仓内双专家和流匹配，与 Fast-WAM 共享 Wan 模块。候选端只加载本地资产，使用 Transformers 5.22.2 和 Diffusers 0.37.0，环境中无法导入 `openwam` 或 `fastwam`。参考端单独运行 OpenWAM `74457862`。两端独立读取 LIBERO Spatial，Ascend 910 单卡、全局 batch 1、种子 42、BF16、确定性算法、固定学习率 1e-4。

| 端到端在线训练 | 三轮各 50 步耗时（秒） | 样本/秒 | 毫秒/步 | 峰值 GiB |
|---|---|---:|---:|---:|
| OpenWAM | 152.019 / 150.305 / 149.162 | 0.333 | 3006.1 | 56.971 |
| WorldTrainer，冻结编码器按需上卡 | 202.405 / 200.391 / 218.091 | 0.247 | 4048.1 | 46.067 |

100 步输入、分项与总损失、梯度和更新抽样以及终点参数通过零容差检查，总损失最大绝对差为 0。首次测试中动作分支 Q/K 归一化合并两次 FP32 转换，前向一致但反向舍入改变。恢复原有转换顺序后，单步额外核对了全部 1,651 个裁剪前梯度。共享模块改动后 Fast-WAM 的 100 步对照也通过。每轮独立预热 10 步，六次计时的全部 60 步损失均与对应精度轨迹相同。

另用普通训练入口开启确定性算法，比较连续两步与在第 1 步断点恢复。由于共享盘部分视频文件句柄失效，仅这项检查使用 `--set training.shuffle=true --set training.seed=96`，实际窗口为演示 1279 第 61 帧和演示 1265 第 41 帧。2,089 个模型张量、4,953 个优化器张量、参数组、随机状态和窗口完全一致。导出权重与恢复后断点逐张量相同，保留原始参数名并通过隔离环境重载。本次不更新历史 1,000 步和闭环结论。

<a id="fastwam-standalone"></a>
### Fast-WAM 独立训练 · 2026-12-30

在 `84b7635d` 的仓内配置上替换双专家、流匹配、UMT5 和数据处理，使用 Diffusers 0.37.0 的 Wan VAE 与 Transformers 5.22.2 分词器。候选环境中无法导入 `fastwam` 或 `lerobot.scripts`，源码搜索路径不含上游仓库。参考环境单独运行 FastWAM `7faa7110`。[复跑命令](../../src/embodied/models/fastwam/README.md#复现训练对照)使用相同的 LIBERO Spatial 窗口、全局 batch 1、种子 42、BF16、确定性算法和固定学习率 1e-4。

| Ascend 910 单卡 | 三轮各 50 步耗时（秒） | 样本/秒 | 毫秒/步 | 峰值 GiB |
|---|---|---:|---:|---:|
| FastWAM | 93.673 / 94.558 / 93.984 | 0.532 | 1879.7 | 56.968 |
| WorldTrainer 独立版，文本常驻 + 两进程预取 | 97.605 / 96.501 / 95.342 | 0.518 | 1930.0 | 56.969 |

- 独立读数的 100 步总损失、视频损失、动作损失、裁剪前梯度范数均逐步一致。随机条件、学习率、梯度和 AdamW 更新抽检通过。终点 1,651 个训练张量摘要一致，438 个冻结张量未变。VAE 只转换键名，每个源张量对应一个目标张量。
- 两端各三次独立启动，分配到同机不同设备并行运行。每次预热 10 步，计时 50 步，六次采样和逐步损失一致。吞吐中位数相对同组官方低 2.61%。主机及存储负载可能影响绝对值。面板保留历史 DrivingSDK 计时，已用新基线复核采样、资产和损失证据。
- 默认卸载路径单独验证连续两步和首步保存后续训。确定性模式下全部模型张量、Adam 两阶矩、计数器、参数组、随机状态和导出权重一致。普通算法下损失和模型张量相同，但首个视频卷积的 Adam 一阶矩出现约 5.96e-8 的差异，严格续训检查未通过。复测时在启动训练前调用 `torch.use_deterministic_algorithms(True)`，不改变普通训练默认值。
- 新实现能恢复 `84b7635d` 的第一步断点。导出后严格重载，在相同旧导出、窗口 96 和种子 42 上，新旧推理的 32 × 7 个动作值完全一致。本轮未重测 1,000 步收敛与闭环成功率。

<a id="fastwam-performance"></a>
### Fast-WAM 单卡训练对照 · 2026-12-29

默认使用**按需载入**。冻结的文本权重保留在 CPU，每个微批在设备上临时使用一份副本，编码结束直接释放。相比原始逐微批迁入、迁出，吞吐提升 33.3%，峰值显存不变。主机须持续容纳一份冻结权重。

显存充足时可选**常驻 + 预取**。文本编码器常驻设备，两个读取进程各预取一个批次。该组合用到已有的驻留和读取选项，绕过按需载入路径。相对原始卸载吞吐提升 59.7%，峰值显存增加 10.58 GiB。相比同组官方实现，吞吐仍低 4.14%。

| WorldTrainer 配置 | 官方样本/秒 | WorldTrainer 样本/秒 | 毫秒/步 | 峰值 GiB | 对原始卸载加速比 | 对同组官方吞吐 |
|---|---:|---:|---:|---:|---:|---:|
| 原始卸载 | 0.527 | 0.313 | 3191.8 | 46.387 | 1.000× | -40.58% |
| 按需载入 | 0.534 | 0.418 | 2395.1 | 46.387 | 1.333× | -21.79% |
| 文本常驻 | 0.521 | 0.470 | 2129.1 | 56.969 | 1.499× | -9.79% |
| 常驻 + 预取 | 0.522 | 0.500 | 1998.9 | 56.969 | 1.597× | -4.14% |

原始卸载和仅文本常驻使用 `2366e622`，按需载入和常驻加预取使用该版本加本次文本编码改动。每组对照 FastWAM `7faa7110`。单卡 Ascend 910、LIBERO Spatial、全局 batch 1、种子 42、BF16、确定性算法、固定学习率 1e-4。双相机和文本均在线处理。各组在同一主机的独立设备上并行计时，每轮轮换设备。每组两侧各启动 3 个独立进程，每次预热 10 步、计时 50 步。表中采用吞吐与步时中位数、最大已分配显存，百分比使用未舍入值。主机及存储负载可能影响绝对吞吐。

- 四组共享同一次独立官方精度轨迹。100 步总损失、视频损失、动作损失和裁剪前梯度范数逐步一致。输入、监督量、随机条件、学习率、梯度及 AdamW 更新抽检均通过，第 100 步全部 1,651 个训练张量与参考一致，438 个冻结张量保持不变。24 次计时的 60 步采样计划、逐步损失与计时窗口的监督量均一致。未复测长程收敛和策略成功率。
- 每组统计 150 个计时步。原始卸载每步将文本权重迁回 CPU 的主机调用平均耗时 729.8 ms，按需载入省去该调用。仅常驻与常驻加预取的主机读取等待分别为 201.6 和 4.7 ms。以上主机计时可能包含设备等待，不代表纯传输耗时。
- 复跑原始卸载和仅常驻时在 `2366e622` 上分别执行下方默认和仅驻留命令，模型列表只保留 `fastwam`。在当前代码上使用新输出目录执行默认和常驻加预取命令。[训练命令与回退设置](../../QUICKSTART.md#冻结编码器常驻设备)中移除常驻和预取选项即可恢复默认显存占用。

<a id="resident-bench"></a>
### 编码器驻留与数据加载实机对照

在 `embodied/` 下准备各模型资产和原生训练环境。每次使用新输出目录。先用当前提交重测默认卸载配方，再逐项开启驻留和预取。以下各组均调用原生参考，WorldTrainer 单独应用优化。Fast-WAM 的 VAE 已在线驻留。

```bash
python -m benchmarks.training.suite --device npu --spatial --models fastwam openwam_alpha --output outputs/base
python -m benchmarks.training.suite --device npu --spatial --models fastwam openwam_alpha --resident-encoders text_encoder --output outputs/text
python -m benchmarks.training.suite --device npu --spatial --models openwam_alpha --resident-encoders text_encoder vae --output outputs/both
python -m benchmarks.training.suite --device npu --spatial --models openwam_alpha --resident-encoders text_encoder vae --loader '{num_workers: 2, prefetch_factor: 1}' --output outputs/prefetch
python -m benchmarks.training.suite --device npu --spatial --models fastwam --resident-encoders text_encoder --loader '{num_workers: 2, prefetch_factor: 1}' --output outputs/fast-prefetch
python -m benchmarks.training.panel --merge --source "$(git rev-parse --short HEAD)" --output outputs/fastwam.html outputs/fast-prefetch/fastwam
python -m benchmarks.training.panel --source "$(git rev-parse --short HEAD)" --output outputs/resident.html outputs/text/fastwam outputs/both/openwam_alpha
```

`--spatial` 默认先运行 100 步零容差独立对照，再按同一种子和前 60 个窗口预热 10 步、计时 50 步，独立重复三轮。长程实验可加 `--steps 1000`。独立环境用 `--reference-python` 指定参考端。主面板只展示 Fast-WAM 吞吐最高的已验证配置，其他配置保留在[实测表](#fastwam-performance)中。更新时使用 `--merge` 覆盖原生结果。需要在本地比较多组配置时可另加 `--variant` 命名。更新基线后，DrivingSDK 记录需要与对应配方的来源及三轮数据匹配。面板需要完整的 accuracy 和 performance 目录，包括原始轨迹、采样计划、归档和逐轮损失。保留原有历史数字，未经复测不更新。

普通两步自测只用于排查。新发布的单卡原生结果要求 Spatial 轨迹，其他面板路径也至少验证 100 步。零学习率步骤允许权重不变，整个验证窗口仍须有真实更新。工作量或资产不匹配、缺失更新和证据不足均阻止发布。热路径的主机计时包含异步等待，不可直接相加。驻留时对应的迁入、迁出字段应消失，`conditioning_host_ms` 仍保留。

## π0.5、Fast-WAM、OpenWAM-α 和 Cosmos3-Edge 单卡对照

2026-12-26 在 `2c2c6fe5` 加本轮适配上实测，使用 Ascend 910、CANN 9.1.0、PyTorch 2.10.0 和 torch_npu 2.10.0.post7。上游版本分别为 LeRobot `b07adcc5`、FastWAM `7faa7110` 和 OpenWAM `74457862`。π0.5 对照 LeRobot，Cosmos3-Edge 对照 OpenWAM 的单系统实现。

两端全局 batch 1，种子 42，在线取数。独立管线从原始数据开始，对照输入和训练更新。共享输入共用 WorldTrainer 的数据处理和模型构造，参考侧执行上游更新步骤。两种口径分别从初始权重启动，不能将吞吐差值直接折算成数据处理耗时。表内每格按**上游 / WorldTrainer** 排列。吞吐为三轮中位数，显存为三轮峰值分配量的最大值。每轮单独启动，预热 10 步、计时 50 步。

| 模型 | 对照方式 | 吞吐（样本/秒） | 峰值显存（GiB） |
| --- | --- | ---: | ---: |
| π0.5 | 独立管线 | 2.132 / 2.158 | 22.476 / 22.476 |
| π0.5 | 共享输入 | 2.118 / 2.129 | 22.476 / 22.476 |
| Fast-WAM | 独立管线 | 0.535 / 0.314 | 56.968 / 46.387 |
| Fast-WAM | 共享输入 | 0.324 / 0.319 | 56.776 / 46.387 |
| OpenWAM-α | 独立管线 | 0.327 / 0.227 | 56.971 / 46.062 |
| OpenWAM-α | 共享输入 | 0.232 / 0.219 | 57.278 / 46.062 |
| Cosmos3-Edge | 独立管线 | 1.397 / 1.187 | 15.316 / 15.324 |
| Cosmos3-Edge | 共享输入 | 1.282 / 1.283 | 15.690 / 15.324 |

零容差抽检覆盖每步损失、梯度、参数更新和优化器状态，结果为 `sampled_match`。独立管线下 π0.5 检查 4 步，其余模型各检查 2 步。共享输入均检查 4 步。精度检查与计时在不同进程中执行，计时窗口不做逐步参数比对。结果不代表长期收敛或闭环策略成功率。

这四个模型在 NPU 上的独立管线均按顺序取样。计时后核对六个窗口每一步的有效监督量，任何一项不同均标为 `inconclusive`。例如 Cosmos3-Edge 每轮计时均有 450 帧、16,000 个有效动作坐标。独立管线下 WorldTrainer 吞吐比 OpenWAM 低约 15%，共享输入下两端接近。需单独采集分阶段耗时才能定位原因。

[面板](EmbodiedBench.html)可按模型切换对照方式。以下命令从原始归档重算指标并生成离线面板。传入本次需要展示的全部模型目录，缺少精度记录或统计与原始数据不符时生成失败。模板中的 GR00T 历史数据保持不变。

```bash
python -m benchmarks.training.suite --models cosmos3_edge --track reference --device npu --steps 100 --output outputs/shared
python -m benchmarks.training.suite --models cosmos3_edge --device npu --spatial --output outputs/edge-spatial
python -m benchmarks.training.panel --source "$(git rev-parse --short HEAD)" --output outputs/bench.html \
  outputs/edge-spatial/cosmos3_edge outputs/shared/cosmos3_edge
```

Cosmos3-Edge 另做了两卡 Torch 与 Hyper FSDP2 对照。前两步零容差抽检通过。累积 2 次、全局 batch 4 的 4 步续训实验也通过，两端手工规约检查的梯度最大绝对误差均为 0。在第 2 步保存并重新启动，后 2 步损失、梯度范数和最终状态都与连续训练一致。数据读取和组批的主机耗时只用于性能分析，精度比较仍检查每卡样本、随机状态和监督量。

```bash
python -m benchmarks.training.suite --models cosmos3_edge --track backends --phase continuity \
  --steps 4 --split 2 --accumulation 2 --scratch /path/to/scratch --output outputs/edge-replay
```

## 四个模型的 LIBERO Spatial 长程训练

从 `embodied/` 目录启动，沿用各模型的权重、处理器和数据依赖。四个模型都需要 `ASSET_ROOT/data/LIBERO_LeRobot_v3/libero_spatial/meta/tasks.parquet` 确定十条任务指令。OpenWAM-α 和 Cosmos3-Edge 从 OpenWAM-LIBERO 中按指令选取 Spatial 子集。不同版本的数据集可能包含不同演示，不能把同名任务当作逐帧配对。

以下示例固定全局 Batch 4、种子 42 和 1,000 次更新。π0.5 和 Cosmos3-Edge 使用两卡、累积两次。Fast-WAM 和 OpenWAM-α 使用四卡、累积一次。每次运行指定新的输出目录。

```bash
torchrun --standalone --nproc-per-node=2 -m benchmarks.training.policy_convergence pi05 \
  --accumulation 2 --steps 1000 --interval 100 --export-steps 0 500 --save-every 500 --output outputs/pi05-long
torchrun --standalone --nproc-per-node=4 -m benchmarks.training.policy_convergence fastwam \
  --accumulation 1 --steps 1000 --interval 100 --export-steps 0 500 --save-every 500 --output outputs/fastwam-long
```

每个任务留出最后一条完整演示，每条取四个固定位置。对每个位置固定预处理和扩散采样种子，验证结束后恢复训练随机状态。每步检查实际训练窗口的轨迹编号，遇到留出轨迹或缺失记录即停止。留出范围仅覆盖本次训练，无法排除初始权重曾接触这些演示。

- `spec.json` 记录配置、代码来源和留出位置。`training.jsonl` 记录每步训练指标和来源。`validation.json` 保留每个验证点的逐样本指标和按有效监督量加权的均值。
- `step-*/export` 是仿真用的原生导出，末步自动导出。中间断点可用 `--resume outputs/pi05-long/resume-500` 在新目录续训，`--steps` 仍为总目标步数。保留原目录中的 spec.json、training.jsonl 和 validation.json。恢复时只继承断点及以前的记录，校验更新连续性和留出集，再从下一步追加。训练趋势覆盖当前优化阶段，spec.json 记录恢复来源和边界。
- 留出损失用于观察泛化趋势。策略成功率需另外运行 LIBERO 闭环仿真，以环境的 `is_success` 为准。

### LIBERO 闭环评测和结果复核

从 `embodied/` 运行。需要已安装的 LeRobot、LIBERO、MuJoCo 和可用的离屏渲染环境，以及各模型对应的推理依赖。下面以 π0.5 为例，替换模型名和路径即可运行其他配方。使用独立进程加载完整导出。每个任务创建一个环境，按顺序执行十个初始状态。可以将不同的 `--task-ids` 分给多个进程，共用同一输出目录，每个任务只能有一个写入者。

```bash
for step in 0 1000; do
  python -m benchmarks.training.policy_libero pi05 --policy-dir "outputs/pi05-long/step-$step/export" \
    --output "outputs/pi05-eval-$step" --skip-unused-rgb
done
python -m benchmarks.training.policy_report outputs/pi05-long \
  --initial outputs/pi05-eval-0 --final outputs/pi05-eval-1000 \
  --output outputs/pi05-policy.json
```

- 每回合静置 10 步后最多执行 280 次控制，以环境的 `is_success` 为准。每个任务使用种子 42–51。每回合保存初始指令、双相机和机器人状态的联合摘要、成功判定、奖励、步数和耗时。评测中断时保留已结束回合的记录，重试整个任务前先移走该任务的不完整文件。
- `--skip-unused-rgb` 只在下一个动作已经排队且策略不使用历史观测时跳过未消费的 RGB 渲染。物理更新、动作执行和成功判定仍逐步进行。关闭该开关可逐步渲染对照。
- π0.5 使用导出的处理配置、仓内处理器和动作队列，执行 10 步后重新规划。NVIDIA LIBERO v3 的夹爪目标为 1 张开、0 闭合。环境处理器没有反转这一维，因而在夹爪末端用 `sign(0.5 - open)` 转成 LIBERO 的 −1 张开、+1 闭合。π0.5 的起点与终点使用相同转换。Fast-WAM 用两路 224 × 224 图像、8 维状态和原生归一化，预测 32 步、执行 10 步。OpenWAM-α 和 Edge 复用训练的 320 × 384 相机布局和 EEF10 统计，原生同步去噪 10 次，预测并执行 32 步。按两列旋转矩阵恢复轴角，张开量取负后交给仿真。统一回合预算与部分上游默认值不同。
- `policy_report` 复算训练首尾各 250 步均值和逐次留出损失，检查轨迹隔离、4,000 个不重复的训练位置、固定验证样本和随机种子、重规划间隔、每个任务的十个初始状态及终点导出路径。提供 `--initial` 时还检查逐回合配对，统计从失败转为成功和从成功转为失败的回合数。省略该参数仅报告终点。95% Wilson 区间按独立回合近似。不同配方的损失量纲、初始权重和模型可见信息不同。

<a id="nano-action"></a>

### Cosmos3-Nano 的 LIBERO Spatial 动作微调配方

[当前配置](configs/nano_spatial.toml)选择 NVIDIA 的 [action_policy_libero_nano](https://github.com/NVIDIA/cosmos-framework/blob/b52271d822c7559a255a7874011e6a2e115735fc/cosmos_framework/configs/base/experiment/action/posttrain_config/action_policy_libero_nano.py)，数据改用 Spatial。训练分别记录视频和动作损失。[控制器](nano_libero.py)将模型输出的 16 步动作转换成仿真器的七维控制指令。成功率只衡量这条控制路径。上游的 [vision_sft_nano](https://github.com/NVIDIA/cosmos-framework/blob/b52271d822c7559a255a7874011e6a2e115735fc/examples/toml/sft_config/vision_sft_nano.toml) 属于独立的视觉生成训练任务。

沿用[八卡 DROID 对照的环境和已转换基座](../../src/embodied/models/cosmos3_nano/AGENTS.md)，改用 NVIDIA 的 `action_policy_libero_nano` 和 Spatial 数据。设置 `LIBERO_ROOT` 指向本地 `libero_spatial` 目录，保留 `BASE_CHECKPOINT_PATH`、`WAN_VAE_PATH` 和 `COSMOS_CKPT`。从 Cosmos Framework 仓库根目录启动，确保独立项目及其 `benchmarks` 包可导入。训练使用四卡、每卡一个窗口。推理用单卡进程，整套终点权重必须包含动作头。

```bash
torchrun --standalone --nproc-per-node=4 -m benchmarks.training.nano_spatial --output outputs/nano-long
torchrun --standalone --nproc-per-node=1 -m benchmarks.training.policy_libero cosmos3_nano \
  --policy-dir outputs/nano-long/step-1000/export --output outputs/nano-eval --skip-unused-rgb
python -m benchmarks.training.policy_report outputs/nano-long \
  --final outputs/nano-eval --output outputs/nano-policy.json
```

**NPU 初始化与导出**　当前版本的 Cosmos Framework 在 `to_empty` 后只为 CUDA 自动执行网络初始化。训练和推理现在都显式调用网络的 `init_weights`，再严格加载检查点。基座不含的动作头保留新初始化，完整训练终点则加载已训练的动作头。DCP 不包含旋转位置编码的 `inv_freq` 和扩散时间的 `_timestep_frequencies`。新实验在各卡核对这两个 FP32 向量的摘要，写入训练说明和导出目录的 `frequencies.json`。评测重建向量并检查摘要，汇总时复核训练、导出和仿真的记录。

**历史权重**　缺少频率记录的旧 NPU 导出可能无法重现训练行为。只有留有对应训练频率、且已在相同网络输入上独立复核过的旧实验，才适合用 `--nano-replay <记录.json>` 回放。该文件含原始 DCP 的 `.metadata` 文件摘要 `dcp_metadata_sha256` 及以完整缓冲区名称为键的 `buffers` 数组映射。回放仅用于推理，不能覆盖带 `frequencies.json` 的新导出。不要从另一份权重套用向量。缺少可验证记录时，应从基座使用完整初始化重新训练。

训练读取 17 帧双相机图像和 16 步相对末端动作。全量数据按完整演示划分，45,026 个有效训练窗口、10 条留出演示。每个更新随机抽取四个不同的训练窗口。验证时复制输入，避免 NVIDIA 执行器消耗原批次，并隔离优化器的模态统计。采用 NVIDIA 的学习率配置和 500 步预热，缩小了上游训练批次和总步数。推理使用原生提示词、分位数统计及旋转转换，去噪 10 次，每 16 步重规划。当前默认将 NVIDIA 的夹爪张开量转成二值指令。推理按训练时的 JSON 结构将相机布局写入镜头字段，动作描述只保留指令。复跑 12 月 26 日的对照需加 `--nano-gripper continuous --nano-legacy-prompt`。这里的结果仅适用于 LIBERO，DROID 使用不同的动作空间。

<a id="libero-spatial-results"></a>

## LIBERO Spatial 长程训练实测（2026-12-26）

五个模型均由 WorldTrainer 驱动，在昇腾 NPU 上用 Torch FSDP2、全局 Batch 4、种子 42 各更新 1,000 步。训练总损失比较首尾各 250 步的均值，留出损失比较第 0 步与第 1,000 步。π0.5 只报告策略损失。不同模型的损失定义和尺度有差异。

| 模型 | 训练总损失 | 留出总损失 | 留出动作损失 | 起点成功 | 终点成功 | 变化（百分点） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| π0.5 | 0.2521 → 0.1102 | 0.8806 → 0.1080 | — | 1/100 | 93/100 | +92 |
| Fast-WAM | 0.2519 → 0.2382 | 0.2341 → 0.2254 | 0.0590 → 0.0622 | 96/100 | 80/100 | -16 |
| OpenWAM-α | 0.2842 → 0.2119 | 1.1977 → 0.2213 | 1.0144 → 0.0826 | 0/100 | 5/100 | +5 |
| Cosmos3-Edge | 0.6490 → 0.4097 | 1.8823 → 0.4632 | 1.5787 → 0.2857 | 0/100 | 0/100 | 0 |
| Cosmos3-Nano | 17.6312 → 4.5879 | 23.7222 → 3.3615 | 1.4800 → 0.1397 | 未测 | 0/100 | — |

- 共 900 个闭环回合。每个检查点都跑完 10 个任务，每个任务 10 次，静置 10 步后最多执行 280 步。逐回合核对初始指令、双相机图像和机器人状态，均与 GR00T 的 100 个参考初态一致。Nano 未保存随机初始化的动作头，仅评测终点。
- π0.5 新增 92 次成功，未丢失原有成功回合。起点和终点均使用本次导出的处理器和相同夹爪映射。Fast-WAM 从已在 LIBERO 上微调的权重出发，新增 2 次成功，另有 18 次转为失败。留出总损失略降，动作损失和闭环成功率均变差。
- OpenWAM-α 的 5 次成功来自任务 1、5 和 8，分别成功 1、2、2 次。Edge 和 Nano 的留出动作损失明显下降，终点均未完成任务。0/100 在独立回合假设下的 95% Wilson 区间约为 0%–3.7%。单个训练种子无法衡量重复训练的波动。
- 每个模型的 4,000 个训练位置均无重复，未使用本次留出的演示。π0.5 与 Fast-WAM、OpenWAM-α 与 Edge 各自组内的每一步使用相同的四个位置，跨卡顺序有差异。Nano 与 π0.5 的 40 个留出位置一致，训练窗口由 NVIDIA 采样器单独构造。
- 这些数据用于评估各自配方在 1,000 步内的表现。没有在此轮独立重训官方框架，也未评估 DROID。此前 GR00T 的全局 Batch 16、1,500 步双端 DDP 对照中，LeRobot 和 WorldTrainer 各成功 18/100，单独列示。

### 2026-12-28 LIBERO Spatial 单侧策略诊断

下表配对的是 WorldTrainer 不同训练或控制设置下的相同仿真初态。没有同步更改和重训开源参考端，全部结果单列，不更新跨框架基线。

共完成 19 组完整复测，每组采用 10 项任务、每项 10 个回合，沿用旧实验的指令、种子、初始画面和机器人状态。每回合最多 280 步，按环境的 `is_success` 统计。新增和转败仅在表中指定的两组间统计。完整分任务计数和其他试验保存在[历史版本的策略复测区](https://github.com/Cui-yshoho/hyper-parallel/blob/19de598fea8532726fbe629f7b4d437c8a08133f/embodied/benchmarks/training/EmbodiedBench.html)。单个训练种子，部分配置经过小样本筛选。

| 模型 | 配对设置 | 成功回合 | 新增 | 转败 |
| --- | --- | ---: | ---: | ---: |
| Fast-WAM | 固定 1e-4 → 峰值 1e-5、预热 50 步、余弦降至 5% | 80 → 96 | 17 | 1 |
| GR00T N1.7 | 1,500 步 DDP → 追加 2,000 步，监督和执行均取 16 步 | 18 → 44 | 34 | 8 |
| OpenWAM-α | 同一权重，每 32 步 → 每 10 步重新规划 | 5 → 14 | 12 | 3 |
| Cosmos3-Edge | 累计 3,000 步，每 10 步重规划，原模型 → 增加动作位置编码 | 0 → 4 | 4 | 0 |
| Cosmos3-Edge | 累计 3,000 步，每 32 步重规划，原模型 → 增加动作位置编码 | 0 → 8 | 8 | 0 |
| Cosmos3-Nano | 从基座训练 1,000 步，旧实现 → 完整初始化并修正提示词和夹爪转换 | 0 → 0 | 0 | 0 |
| Cosmos3-Nano | 新版原生初始化，1,000 步 → 累计 2,000 步 | 0 → 10 | 10 | 0 |
| Cosmos3-Nano | 累计 3,000 步，逐步二值夹爪 → 按段控制夹爪 | 0 → 0 | 0 | 0 |
| Cosmos3-Nano | 3,000 步 → 5,000 步，追加阶段以 25% 概率从纯噪声训练 | 0 → 0 | 0 | 0 |
| Cosmos3-Nano | 同一 5,000 步权重和控制器，恢复训练时的两组频率 | 0 → 19 | 19 | 0 |

- Fast-WAM 两组复用完全相同的 4,000 个训练窗口。新终点与训练前的 LIBERO 微调权重各成功 96 次，二者直接配对有 2 次新增、2 次转败。
- GR00T 单独把执行步数缩到 8，结果为 14/100。追加训练保留 16 步执行，从旧 WorldTrainer 权重严格重载，跳过原 24,000 个窗口，全局 Batch 8，峰值 3e-5，预热 80 步，余弦降至 10%。同一 16 步监督下的留出损失从 0.16014 降到 0.09829。多个因素同时变化，且新配方只训练了 WorldTrainer，不能据此比较框架优劣。
- Edge 两组使用相同的 8,000 个追加窗口和逐步学习率。先按每 10 步重规划测试。3,000 步时，位置编码将留出动作损失从 0.20369 降到 0.08204。夹爪开合切换中位数从每回合 153 次降至 5 次，首次闭合中位数从第 13 步移至第 41 步。任务 0 和 7 各成功 2 次，双侧精确 McNemar 检验 p = 0.125。2,000 步时，两组都是 2/100，成功回合不同。FP32 主权重和夹爪按段控制也未使原模型的 3,000 步终点完成任务。
- Edge 按原有的 32 步重规划间隔复测同一对 3,000 步终点。加入位置编码后，夹爪开合切换中位数从 139 降至 21 次，任务 0、1、5、8 分别成功 4、1、1、2 次，配对检验 p = 0.0078125。仅将带位置编码的模型从 10 步改为 32 步时，新增成功 7 次、转败 3 次，p = 0.344，尚不足以判定哪种间隔更好。
- Nano 修正了提示词中重复的相机说明，40 个留出窗口的结构化提示词匹配由 0/40 升至 40/40。3,000 步时按段控制令每回合夹爪开合切换中位数从 115 次降至 1 次，仍未完成任务。继续训练至 5,000 步后，留出动作损失从 0.06877 变为 0.07183，仍为 0/100。10 个留出起点分别轮换任务指令、轮换图像、改变采样种子，首段 16 步的平移指令平均绝对变化依次为 0.0095、0.0580、0.1965。采用的是 Spatial 数据，不能与上游 `libero_10` 直接比较。

**Nano 复测修正**　上面的 Nano 零成功组在推理时使用了与训练不一致的频率。固定同一个观测、动作噪声、视频噪声和扩散时间后，首轮去噪的 16 × 10 个有效动作坐标平均绝对差为 0.19489。只修正旋转位置编码后为 0.00833，同时修正扩散时间编码后逐元素一致。旧权重按核验过的训练频率回放，首次闭合中位数从第 15 步移至第 44 步，开合切换中位数从 82 次降至 16 次。闭环新增成功 19 次，分布在 5 项任务，95% Wilson 区间为 12.5%–27.8%。此前关于采样和条件敏感性的结果受该问题影响，不能据此断定模型没有学会任务。正式回放命令在每项任务的前两回合复现了 5,047 步动作和状态。

**Nano 从基座重训**　新实现复用旧版 1,000 步的 4,000 个训练窗口，固定验证迭代为 0，留出动作损失从 1.51501 降至 0.07854。独立四卡重载后，40 个窗口的结果逐条一致，训练、导出和评测的频率摘要一致。此时仍为 0/100。两次训练还存在动作头初始化、提示词和夹爪转换差异，不能用这组结果单独衡量编码修复的影响。

继续沿用相同初始化和动作映射，累计 2,000 步时为 10/100，其中任务 0 成功 8 次、任务 5 成功 2 次。该结果只描述这次动作微调。

### LIBERO Spatial 复测方法

保留上表的历史结果。Nano 当时的验证代码固定了窗口和随机种子，但上游还会用训练步数和进程编号生成扩散时间。历史曲线混入了不同扩散时间的影响。新版验证同时固定 `validation_iteration`，退出验证时恢复实际训练步数。续训时复核原终点的留出结果。若初始化变化引起不一致，停止该次续训，保留原始记录。

以下是同一套 Spatial 任务的诊断命令。`outputs/openwam-long` 与 `outputs/edge-long` 分别指 OpenWAM-α 和 Edge 的标准 1,000 步实验目录。每组分配独立输出目录。评测默认覆盖 10 个任务，每个任务 10 个回合。可用 `--task-ids` 分配不相交的任务，`--episodes 1` 只用于小样本诊断。`--trace` 记录各步末端位置、夹爪间距和七维动作，避免仅凭损失判断抓取质量。

```bash
# Fast-WAM 从相同的 LIBERO 权重重新训练，降低峰值学习率
torchrun --standalone --nproc-per-node=4 -m benchmarks.training.policy_convergence fastwam \
  --steps 1000 --peak-lr 1e-5 --warmup-steps 50 --min-lr-ratio 0.05 --output outputs/fast-decay

# OpenWAM-α 只改变执行前缀，预测长度仍为 32
python -m benchmarks.training.policy_libero openwam_alpha \
  --policy-dir outputs/openwam-long/step-1000/export --horizon 10 \
  --trace --skip-unused-rgb --output outputs/openwam-h10

# Edge 从上轮 1,000 步终点继续到累计 3,000 步
torchrun --standalone --nproc-per-node=2 -m benchmarks.training.policy_convergence cosmos3_edge \
  --warm-start outputs/edge-long --steps 3000 --accumulation 2 --export-steps 2000 \
  --peak-lr 7.5e-5 --warmup-steps 100 --min-lr-ratio 0.1 --output outputs/edge-stage2

# Nano 使用上文的 Cosmos Framework 环境，追加 2,000 步
torchrun --standalone --nproc-per-node=4 -m benchmarks.training.nano_spatial \
  --warm-start outputs/nano-long --steps 2000 --export-steps 1000 --output outputs/nano-stage2
```

- `--warm-start` 重新创建优化器，从前一轮未使用的窗口继续采样。上例的 Edge 终点在 `step-3000/export`，Nano 终点在 `step-2000/export`，两者累计都训练了 3,000 步。需要保留优化器状态时使用支持断点恢复的训练入口。
- Edge 和 OpenWAM-α 在 Warm Start 后可用 `--save-every` 保存完整断点。例如给上面的 Edge 命令增加 `--save-every 1000`，中断后用 `--resume outputs/edge-stage2/resume-2000` 替换 `--warm-start outputs/edge-long`，并改用新的输出目录。保持总目标步数和余弦调度参数不变。恢复时直接读取断点的优化器、随机数及阶段起点，第 2,001 步使用本阶段第 1,001 次更新的学习率。旧版带余弦调度的断点缺少阶段起点时，需要断点上一级目录的原始 `spec.json`。
- Nano 可沿前一阶段的 `warm_start` 路径追溯训练历史，复核每段终点和下一段起点、窗口偏移与重复采样。保留各阶段的目录和日志。`--terminal-probability 0.25` 表示每个训练样本有 25% 概率在视觉与动作共享的扩散时间上采用纯噪声起点。默认值为 0，留出验证始终沿用原采样配置。
- Edge 单系统上游实现给动作和状态使用恒等旋转位置编码，动作投影中的正弦信号表示扩散时间。给上面的 Edge 命令加 `--edge-action-positions` 可独立启用 32 个动作位置的可学习偏置。偏置零初始化，投影后按 16 倍残差相加。该实验会扩展模型参数和导出配置，评测时使用本库的重载入口恢复。默认关闭，原始检查点不变。
- Edge 和 OpenWAM-α 可选 `--fp32-master`，在本地分片上以 FP32 保存 AdamW 主权重和动量，再写回 BF16 计算权重。此实验选项仅支持策略导出，不能搭配 `--resume` 或 `--save-every`。
- `--horizon` 控制每次实际执行的动作数，`--denoise-steps` 控制扩散采样步数。OpenWAM-α、Edge 和 Nano 可用 `--gripper-vote` 将实际执行段内的连续夹爪指令取平均，再用符号决定整段开合。其余六维保持原预测。仿真只读取策略观测，轨迹记录不用于生成动作。
- GR00T 的 `model_args.chunk_size` 默认 40。设为 16 时按 16 步读取监督，处理器仍输出 40 × 132 的张量，超出窗口和演示尾部的部分不参与损失。评测已导出策略时可独立设置 `--horizon 16`。
- `policy_report` 继续检查原始 1,000 步标准协议。诊断对照应单独核对模型、导出目录、重规划间隔、夹爪模式、任务和初态。单侧结果单独保存在 JSON 报告中，训练性能面板仅保留双端闭环对照。

<a id="nano-droid"></a>

## Cosmos3-Nano 八卡 DROID 训练对照

以下为 12 月 26 日的历史数据。后续定位到 NPU 初始化遗漏，两端当时共用模型构造逻辑，短程一致性无法排除共同的初始化错误。此处保留原始结果，修正后的数据见[12 月 28 日性能表](#training-performance-1228)。

[Cosmos3-Nano](https://huggingface.co/nvidia/Cosmos3-Nano/tree/2cb71cf6eccc2a8146b1fe1de958835cdb6266d1) 使用 NVIDIA Cosmos Framework 的 DROID 配方，单独记录，不计入 Edge 基线。安装 [Cosmos Framework](https://github.com/NVIDIA/cosmos-framework/tree/b52271d822c7559a255a7874011e6a2e115735fc) 和 LeRobot 依赖。将 `DROID_ROOT` 指向 [Cosmos3-DROID](https://huggingface.co/datasets/nvidia/Cosmos3-DROID/tree/5c11a20accb11497270a5247a7f1e66ad04c956c) 中含 `success/` 的 `droid_plus_lerobot_640x360_20260412/` 目录。

```bash
python -m benchmarks.training.droid_windows "$DROID_ROOT" --windows 4
```

本次使用第一组完整文件中的 27 条成功轨迹，关闭图像增强，按相同轨迹和帧索引读入。检查了轨迹 22 的第 0 帧、轨迹 4 的第 63 帧、轨迹 1 的第 305 帧和轨迹 8 的第 346 帧。三个相机合成的 33 帧画面、初始关节与夹爪状态、后续 32 步绝对动作均逐元素相等。该输入验证与下述训练对照分开执行。

2026-12-26 使用 `d62e8f18` 加本轮适配，在 8 张 Ascend 910 上执行[独立的 Nano 测试入口](cosmos3_nano.py)。[环境、DCP 转换和运行说明](../../src/embodied/models/cosmos3_nano/AGENTS.md)列出了依赖和本地资产。先按 DROID 配方转换并加载 NVIDIA 预训练基座，加载时排除了动作投影和模态嵌入，旧实现未在 NPU 上完整执行上游初始化。两边共用 NVIDIA 的数据管线、模型、FSDP2 分片、损失、裁剪和 AdamW 配置。参考侧直接调用 NVIDIA executor 进行更新，候选侧由 WorldTrainer 驱动。该口径用于比较更新流程，不能推断多机 GPU 吞吐或独立数据管线的性能。

```bash
python -m benchmarks.training.cosmos3_nano --accuracy-steps 100 --output outputs/nano-bench
python -m benchmarks.training.panel --source "$(git rev-parse --short HEAD)" --output outputs/nano.html outputs/nano-bench
```

固定种子 42，将轨迹按卡分配，轨迹内部顺序读取，每卡 1 个窗口，全局 batch 8。精度对照的两步各有 8 组不同的视频和动作窗口。两端每步每卡的输入、损失、梯度范数及 410 个可训练参数分片的梯度、更新后参数与 Adam 两阶矩抽检记录均相同。第 1、2 步总损失为 38.129814 和 36.924778，裁剪前梯度范数为 124.545486 和 90.687180。首次试跑中关闭可迭代采样导致多卡重复取数，该轮已排除，后续精度检查和面板导入均要求跨卡样本不重复。

两端各从同一 DCP 独立启动 3 轮。每轮预热 10 步，在线计时 50 步，共 400 个样本。取最慢卡的计时窗口计算全局吞吐，显存取所有轮次和卡的最大值。数据读取、视频编码和训练更新计入窗口，模型启动和精度检查在窗口之外。

| 实现 | 第 1 轮（样本/秒） | 第 2 轮 | 第 3 轮 | 吞吐中位数（样本/秒） | 平均步时中位数（ms） | 峰值分配显存（GiB/卡） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NVIDIA executor 更新步骤 | 2.451 | 2.499 | 2.565 | 2.499 | 3201.9 | 30.200 |
| WorldTrainer | 2.472 | 2.536 | 2.511 | 2.511 | 3185.9 | 30.232 |

两端吞吐中位数相差约 0.5%，小于各自的轮间波动。短程精度检查覆盖共享执行器下的更新路径，尚未验证长期收敛、闭环成功率或 Hyper FSDP2。

<a id="groot-ddp-performance"></a>

## GR00T N1.7 端到端性能基线

2026-12-26 在 `f5bb0e1d` 加本次计时入口上，使用 LeRobot `b07adcc5` 和同一组 8 张 Ascend 910 实测。WorldTrainer 的中位吞吐比 LeRobot 高 0.08%，远小于轮间波动。两端在这组配置下的吞吐和峰值分配显存接近。

| 实现 | 第 1 轮（样本/秒） | 第 2 轮 | 第 3 轮 | 吞吐中位数（样本/秒） | 平均步时中位数（ms） | 峰值分配显存（GiB/卡） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LeRobot DDP | 13.594 | 12.804 | 13.003 | 13.003 | 1230.5 | 38.590 |
| WorldTrainer DDP | 13.013 | 12.474 | 13.252 | 13.013 | 1229.5 | 38.587 |

第 2 轮 LeRobot 的外层调度进程提前退出，8 个训练进程均完成 120 个微批。复核全部 6 次运行的 48 份逐卡记录后保留本轮。含预热的 5,760 个样本和 2,880 条梯度范数均与独立 DDP 实验的相应记录一致。本次未计量多进程预取和异步 H2D 的收益。

在 `embodied/` 下按[入门说明](../../QUICKSTART.md)准备 GR00T N1.7、LIBERO Spatial 和 LeRobot 环境。单机预留 8 张昇腾卡，选择一个新输出目录。性能入口独立执行，无需重跑 1,500 步训练或 LIBERO 仿真。

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  python -m benchmarks.training.groot_ddp_perf run --root outputs/groot-perf-ddp
```

命令在同一组卡上串行启动 LeRobot 与 WorldTrainer，两端各独立运行 3 轮，第 2 轮交换先后顺序。每轮从同一基础权重开始，每卡微批 1，累积 2 次，全局 Batch 16，固定学习率 0.0001。沿用配对实验的留出划分、训练顺序、逐窗口随机种子、CPU 归一化和有效动作权重。使用同步读取，关闭额外的异步 H2D。LeRobot 的两个微批计为一次优化器更新。

每轮预热 10 次更新，同步设备、重置峰值并对齐各卡后计时 50 次更新。包含在线取数、预处理、前反向、通信、梯度裁剪、优化器更新和训练循环自身的统计开销。初始化、逐张量精度诊断、导出和仿真不计时。全局吞吐为 800 个窗口除以最慢卡的完整计时秒数。平均步时为该耗时除以 50。面板展示三轮中位数和范围，显存取所有轮次与卡的峰值分配量最大值。

`run{1,2,3}/<实现>/rank*.jsonl` 保存每张卡的实际样本、梯度范数、时间和显存。汇总时独立读取数据集元信息，校验所有卡的训练窗口与动作坐标数，并核对基础权重摘要、训练步数、留出划分和 Torch 版本。结果写入 `performance.json`。该文件仅包含性能结果，精度需独立验证。若六个作业均已完成但尚未生成汇总，可单独执行 `python -m benchmarks.training.groot_ddp_perf summarize --root outputs/groot-perf-ddp`。

## GR00T N1.7 训练正确性基线

**问题**　从同一份 GR00T-N1.7-3B 权重和 LIBERO Spatial 原始轨迹出发，WorldTrainer 能否复现 LeRobot 的训练更新，并训练出任务成功率相近的策略？

从 `embodied/` 启动。按 [QUICKSTART.md](../../QUICKSTART.md) 设置 `ASSET_ROOT`，使用 LeRobot b07adcc5、Accelerate 和本地 Cosmos 处理器。可通过 `--reference-python` 指定 LeRobot 环境。留出评测和仿真统一使用启动命令的 Python 环境。仿真需要 hf-libero、模拟器资产和可用的 MuJoCo 渲染后端。输出目录必须为新目录。

```bash
# 首次联调。两边各训练 10 步，只验证一个任务的一次回合能否执行
python -m benchmarks.training.groot --check-steps 2 --steps 10 --task-ids 0 --episodes 1 \
  --output outputs/groot-link

# 单卡昇腾完整流程。可用 --device cuda 改用 GPU
python -m benchmarks.training.groot --output outputs/groot-baseline
```

| 阶段 | 对照方式 | 主要记录 |
| --- | --- | --- |
| 数据和训练更新 | 默认 100 步，LeRobot 与 WorldTrainer 独立读数。逐步核对轨迹、帧、输入、有效动作坐标、随机采样、损失、梯度、参数变化和 Adam 两阶矩。默认零容差，未通过则停止 | `diagnostic/groot/accuracy/accuracy.json` |
| 分布式训练（可选） | 增加 `--check-backends` 需要两卡。独立执行 WorldTrainer 的 Torch 和 Hyper FSDP2 对照，累积 2 次，训练 128 步，在第 96 步恢复并核对终点 | `backends/groot/continuity/continuity.json` |
| 配对训练 | 丢弃诊断权重。两端从原始权重重新启动，单卡、batch 1、种子 42、固定基础学习率。每个任务最后一条完整轨迹留出。两端独立打乱训练窗口，逐步核对实际轨迹、帧和有效动作数 | `lerobot/result.json`、`worldtrainer/result.json` 和两端的 `metrics.jsonl` |
| 导出和留出评测 | 各自导出策略和处理器，在新进程严格重载并核对训练终点参数摘要。检查轨迹尾部补齐、动作归一化和掩码。每条留出轨迹取 4 个窗口，默认每窗口 2 次固定随机采样 | `evaluation/validation.json` |
| LIBERO 闭环 | 默认 Spatial 全部 10 个任务，每项 10 回合。按任务和回合配对，核对种子、初始观测、指令和步数上限，报告双方成功率、百分点差及仅一方成功的次数 | `evaluation/libero/<实现>/result.json`、`comparison.json` |

**训练与仿真分开运行**　训练机无渲染环境时可先保存两端产物。更换回合数或仿真失败后可再次评测，保留原始训练目录和相同的资产路径、文件及时间戳。

```bash
python -m benchmarks.training.groot --train-only --output outputs/groot-train
python -m benchmarks.training.groot --training-run outputs/groot-train \
  --episodes 10 --output outputs/groot-eval
```

**如何读结果**　`--check-steps` 控制数值诊断，`--steps` 控制重新训练的长度（默认 1,000 步）。`--timeout` 只限制每个诊断子进程，默认 14,400 秒。诊断会读取完整张量并写入逐步记录，需预留磁盘空间。通用 `suite` 的快速检查仍为 2 步。

- `training` 展示首尾各四分之一的训练 Loss 均值。`validation` 给出按有效动作坐标加权的留出 Loss 和首个七维动作在原始控制空间的平均绝对误差。动作预测仅输入观测与指令。
- `libero.overall.delta_pp` 为 WorldTrainer 减去 LeRobot 的成功率差（百分点）。回合缺失或初始观测不一致时不生成可比结论。两边均为零成功不能证明策略有效。
- 1,000 步是单种子短程实验。正式验收需按训练配方确定训练量、多种子复测和可接受的效果差距。未指定质量阈值，`quality_verified` 保持 `false`。历史实验双方共享 LeRobot 的模型和处理器实现。新候选端采用仓内实现，双端闭环成功率仍沿用历史记录。此流程不计时。

<a id="groot-baseline"></a>

### GR00T 单卡基线（2026-12-25）

基于 `907c0e2a`、LeRobot `b07adcc5` 和本次导出重载修复。使用 Ascend 910、PyTorch 2.10.0、torch-npu 2.10.0.post7、GR00T-N1.7-3B 和 LIBERO Spatial。种子 42，全局 batch 1。下列两组实验分别运行。

**训练性能**　从 `embodied/` 执行 `python -m benchmarks.training.suite --models groot --track native --device npu --output outputs/groot-perf`。两步原生诊断通过后，每端独立运行三轮，每轮预热 10 步、计时 50 步。单步均值按当轮耗时除以 50，表中取三轮中位数。峰值分配显存取三轮最大值。

| 实现 | 吞吐中位数（样本/秒） | 三轮范围 | 步时（毫秒） | 峰值分配显存（GiB） |
| --- | ---: | ---: | ---: | ---: |
| LeRobot | 1.688 | 1.627–1.727 | 592.4 | 30.954 |
| WorldTrainer | 1.648 | 1.636–1.743 | 606.6 | 30.949 |

两组吞吐范围重叠。计时包含在线取数至优化器更新，保留各自原生采样和调度，排除精度诊断、模型导出与仿真。测试期间同机其他卡也在运行诊断。

**首动作口径修正**　Spatial 数据的夹爪标签 1 表示打开、0 表示闭合。评估时将标签转换为控制器的 −1 和 +1，再与后处理后的动作比较。下表已从原始权重重算，旧版 MAE 作废。该修正仅影响离线统计，训练、留出 Loss 和仿真动作均未改变。

**10 步联调**　使用上方首次联调命令。两个实现逐步核对了轨迹、帧和有效动作数。重载时将配置中的设备覆盖为 CPU，严格加载原始导出后移到 NPU，并校验各自的训练终点参数。10 条留出轨迹各取 4 个窗口，每窗口采样 2 次。

| 实现 | 留出 Loss | 首动作 MAE | Spatial 任务 0 |
| --- | ---: | ---: | ---: |
| LeRobot | 1.282301 | 0.483847 | 0/1 |
| WorldTrainer | 1.284620 | 0.480408 | 0/1 |

使用 hf-libero 0.1.5、MuJoCo 3.3.7 和 OSMesa。双方初始观测一致，均达到 280 步上限。单回合仅验证流程，尚无跨框架收敛和策略质量结论。

**100 步诊断**　两端各用一张卡，从相同初始权重独立读取顺序窗口。LeRobot 先启动，WorldTrainer 在另一张卡上跟进。实验脚本每两秒检查新记录，使用与最终复核相同的逐步比较函数。100 对完整记录及两端资产清单复核通过，结果为 `sampled_match`。输入、随机采样、梯度、参数更新和 Adam 两阶矩在零容差下通过，所有记录的最大绝对误差均为 0。默认单卡复跑可用 `python -m benchmarks.training.suite --models groot --phase accuracy --steps 100 --timeout 14400 --output outputs/groot-100`。

**1,000 步配对训练与闭环**　重新从原始权重开始，使用固定基础学习率 0.0001。两端打乱后覆盖 373 条训练轨迹，逐步核对的 1,000 个轨迹编号、帧及有效动作数全部一致。训练 Loss 取首尾各 250 步均值。初始权重与两端导出策略使用同一组 80 次留出评测，逐项核对输入、目标、种子和有效坐标数。

| 实现 | 训练 Loss 首段 → 末段 | 留出 Loss | 首动作 MAE | Spatial 成功回合 |
| --- | ---: | ---: | ---: | ---: |
| 初始权重 | — | 1.286742 | 0.495610 | 未评测 |
| LeRobot | 1.247474 → 1.245540 | 1.308609 | 0.509791 | 0/100 |
| WorldTrainer | 1.252446 → 1.244674 | 1.301236 | 0.504298 | 0/100 |

仿真按任务分到 10 张卡，每任务每端 10 回合，种子 42–51。核对 100 对初始观测、指令和步数上限，各端 100 个初始观测摘要互不重复，所有回合均达到 280 步上限。成功率差为 0 个百分点，两端均未成功。首动作 MAE 和留出 Loss 均上升，当前结果不支持收敛或策略可用的结论，`quality_verified=false`。本轮全局 batch 1，共 1,000 个训练窗口，与下文双卡全局 batch 4 的 4,000 个窗口不可直接比较。

## 运行更新对照

在 `embodied/` 目录按 [QUICKSTART.md](../../QUICKSTART.md) 安装项目和对应模型依赖，准备本地资产并设置 `ASSET_ROOT`。默认单卡，FastWAM 使用 CUDA，其余计划使用 NPU，同一环境需能导入 Accelerate 与对应的上游训练模块。各模型可分环境执行。输出目录须为新目录。

```bash
# CPU 自检，只需要训练包和 PyTorch
python -m benchmarks.training.suite --models smoke --output outputs/check

# 昇腾上先用 GR00T 做两步原生精度对照
python -m benchmarks.training.suite --models groot --phase accuracy --device npu --output outputs/groot-check

# 五套模型依次执行，需要满足各自的设备和依赖要求
python -m benchmarks.training.suite --output outputs/libero

# 也可以在各自的依赖环境里单独运行
python -m benchmarks.training.suite --models groot pi05 --output outputs/vla
python -m benchmarks.training.suite --models openwam_alpha --output outputs/openwam
python -m benchmarks.training.suite --models fastwam --output outputs/fastwam
```

默认先做 2 步精度对照。通过后，每个实现预热 10 步、测量 50 步，独立重复 3 轮。某个模型精度不一致或缺少证据时，跳过该模型计时，最终返回非零退出码。`--phase accuracy --steps 5` 可单独延长精度检查。`--phase performance` 仅测性能，精度栏标为 `not_run`。`--timeout` 是每次子进程启动后的最长秒数，默认 3600。

原生诊断默认先运行参考实现。WorldTrainer 运行期间，父进程每秒检查一次两边已完整写入的记录。用 `tail -f outputs/groot-check/groot/accuracy/progress.jsonl` 查看逐步损失、梯度范数、数据位置和误差。发现不一致时停止当前进程，在 `accuracy.json` 中查看步骤、字段和原因。全部通过后仍会复核完整记录、资产清单和执行配置。诊断包含全量张量校验，耗时不能用于估算正常训练吞吐。

## 配置口径

单卡、全局 batch 1、累积 1、种子 42。普通精度检查按顺序采样，`--trajectory` 使用固定 Spatial 窗口。两者均在前向或扩散加噪前设定每步种子。精度探针只读取优化器更新时的实际学习率并逐步精确比较。原生训练循环计划可在 YAML 顶层设置 `lr_mode`，精度与计时共用同一设置。

| `lr_mode` | 实际行为 |
| --- | --- |
| `controlled`（默认） | 构建上游优化器和调度器时使用固定学习率，关闭 FastWAM 的额外预热。WorldTrainer 沿用模型配方。历史固定学习率对照只覆盖这一条件。 |
| `native` | 各端保留自己的学习率策略。上游预热或衰减可能与 WorldTrainer 的固定学习率不同，差异会出现在逐步记录中。该开关仅控制调度，采样、随机种子和设备适配仍按所选测试执行。 |

Fast-WAM 的常规训练和 Benchmark 现在共用 `betas=(0.9, 0.95)`。适配器检查优化器的实参，不再改写 WorldTrainer 的参数组。旧版常规训练默认使用 `beta2=0.999`，复跑这类 `policy_convergence` 实验或从其断点恢复时需加 `--adam-beta2 0.999`。

在计划顶层添加 `loader: {num_workers: 2, prefetch_factor: 1, timeout: 120, async_h2d: false}` 可单独配置 WorldTrainer。参考端保持原读取方式，WorldTrainer 的生效值记录在 `effective_config.loader`。选项和恢复限制见[数据加载说明](../../QUICKSTART.md)。比较读取优化前后应复用同一批窗口，先执行精度检查，再独立计时。

`runner --spatial` 要求两端每轮的采样文件、归档摘要和逐步损失齐全，含预热步。留出集必须覆盖 10 个不同任务，每个任务各留一条独立轨迹和 4 个不同位置，训练窗口不能重复或与留出集相交。证据缺失或冲突时标记为 `inconclusive`。普通顺序计时不能替代 Spatial 计时。

| 计划 | 训练实现与上游参考 | 保留的差异 |
| --- | --- | --- |
| [GR00T N1.7](configs/native/groot.yaml) | [LeRobot GR00T](https://github.com/huggingface/lerobot/blob/b07adcc5e3ce42c26a248236dbb3571f84c28c43/src/lerobot/policies/groot/configuration_groot.py) 的优化器预设与参数分组，按有效动作坐标归约 | 使用 LIBERO Spatial 和本地处理器。原生 LeRobot 另用单卡计划 |
| [π0.5](configs/native/pi05.yaml) | [LeRobot π0.5](https://github.com/huggingface/lerobot/blob/b07adcc5e3ce42c26a248236dbb3571f84c28c43/src/lerobot/policies/pi05/configuration_pi05.py) 的 50 步动作配置和 2.5e-5 学习率，训练专家和投影层 | 使用固定学习率，训练计数含末尾重复动作。[OpenPI 的 pi05_libero](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/training/config.py) 为 10 步、batch 256、峰值学习率 5e-5，不能混用 |
| [OpenWAM-α](configs/native/openwam_alpha.yaml) | [OpenWAM 训练配置](https://github.com/OpenWAM-Official/OpenWAM/blob/74457862cd39f4f0147e99eced627931a5617ed1/configs/train.yaml) 的 BF16、AdamW、1e-4 和权重衰减 0.01 | 使用转换后的 OpenWAM-LIBERO 原生动作数据。每卡微批从上游默认 16 调到 1，固定学习率，冻结编码器按微批搬运 |
| [Fast-WAM](configs/native/fastwam.yaml) | [FastWAM LIBERO 双相机配方](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/configs/task/libero_uncond_2cam224_1e-4.yaml) 的 1e-4 和权重衰减 0.01 | 每卡微批从 16 调到 1，使用 NVIDIA LIBERO Spatial v3、固定学习率、BF16 参数和 AdamW 状态。数据源与上游 no-noops 轨迹不同 |
| [Cosmos3-Edge](configs/native/cosmos3_edge.yaml) | OpenWAM 单系统每个样本使用 9 帧和 32 步动作，冻结理解分支及 VAE | VAE 常驻设备，保留 FP32 时间投影，双卡 FSDP2 将其独立分片 |

## 如何检查差异

- 查看 `results.csv`。每个模型、训练实现占一行。末步 loss、优化器更新前的梯度范数来自精度进程。原生 WAM 对照还会列出视频和动作分支的末步损失。误差列是跨 rank 和更新步的最大绝对差，两端共用。性能列为各轮全局样本吞吐的中位数、最小值、最大值，以及所有轮次的最大显存字节数。缺失结果留空。CPU 自检的显存零值表示无加速卡。
- 查看 `<模型>/accuracy/accuracy.json` 的 differences。先看 CSV 的 `first_difference_step` 和 `first_difference_field`，再对照两行的 `first_difference_episode` 与 `first_difference_frame`。轨迹和帧一致时，进一步检查送入模型的字段摘要、随机状态、总损失和分项损失。FastWAM 读取失败后重试时记录实际返回的样本。相同随机状态不保证噪声与时间步逐元素相同。
- 原生对照按块检查全部参数、实际梯度与 Adam 两阶矩的有限性和摘要，核对冻结参数及相邻更新的连续性。每个张量不超过 1024 个元素时保留全部数值，更大时保留 16 个位置辅助定位。摘要覆盖全部元素。误差列仅覆盖保留的数值。允许唯一且证据完全相同的参数改名。
- 原生诊断记录采样调用的噪声、时间步或时间步索引摘要。两端各自读取本地权重及元数据，诊断时计算文件摘要，计时轮核对文件大小与修改时间。π0.5 还核对两份统计文件中动作和状态的 q01、q99。请为两端提供相同的资产路径。清单不含全部视频，不能证明每个文件都被实际使用。
- `sampled_match` 表示短程诊断通过。缺少采样证据、无法唯一映射参数，或大张量摘要不同且现有数值不足以判断容差时，标为 `inconclusive`，默认停止计时。小型连续浮点输入可使用显式容差，掩码、离散量及仅保留摘要的输入仍严格比较。
- `unsupported` 表示计划与设备不兼容，`failed` 表示运行失败或证据不完整，`mismatch` 表示已发现对照差异。默认零容差。仅当验证协议已指定容差时，向 suite 或精度入口传入 `--atol`、`--rtol`。浮点误差上限为 `atol + rtol × abs(外部参考值)`。掩码、输入摘要、窗口、计数、初始权重抽样及配置保持严格比较。不同分片布局不作逐片比较。
- 原始记录位于 `accuracy/{reference,candidate}/trace-<rank>.jsonl`。性能结果在 `performance/comparison.json`，各轮配置、命令和日志在 `performance/<实现>/<轮次>/`。单卡 WorldTrainer 的原始目录名为 `torch`。抽检记录含少量参数和梯度值，应按训练资产权限保存。

```bash
python -m benchmarks.training.accuracy benchmarks/training/configs/native/groot.yaml --output outputs/groot-accuracy
python -m benchmarks.training.runner benchmarks/training/configs/native/groot.yaml --output outputs/groot-perf
```

## 原生框架环境与命令

```bash
python -m benchmarks.training.suite --track native --models groot \
  --reference-python /path/to/lerobot-env/bin/python --output outputs/groot-native

# 单独生成 π0.5 参考资产，ASSET_ROOT 的变更只在子进程内生效。
python -m benchmarks.training.prepare_pi05 --output outputs/pi05-assets
(
  export ASSET_ROOT="$PWD/outputs/pi05-assets"
  export LEROBOT_PI05_PATH="$ASSET_ROOT/lerobot_pi05"
  python -m benchmarks.training.suite --track native --models pi05 --steps 4 --output outputs/pi05-native
)

export OPENWAM_ROOT=/path/to/OpenWAM
python -m benchmarks.training.suite --track native --models openwam_alpha cosmos3_edge --output outputs/openwam-native

export FASTWAM_ROOT=/path/to/FastWAM
python -m benchmarks.training.suite --track native --models fastwam --device npu --output outputs/fastwam-native
```

- 外部环境需安装 PyYAML、对应训练依赖和本地缓存。LeRobot 使用 b07adcc5。π0.5 另需将 `LEROBOT_PI05_PATH` 指向同一初始权重转换的 LeRobot 目录，包含模型、配置和前后处理器，并保证分词器可离线访问。使用 `--models pi05` 运行。
- WAM 使用对应版本的上游 Git 工作区和 Accelerate。CUDA 入口沿用 DeepSpeed。NPU 单卡使用 [Ascend 适配](adapters/wan_npu.py)，保留上游数据集、训练循环和梯度更新。模型直接使用 BF16，关闭额外自动混合精度，默认使用固定学习率和 AdamW 的 `foreach=False`。FastWAM 在 NPU 上使用等价的实数对旋转编码，关闭 VAE 编译和末尾存盘。默认开启 WAM 的 NPU 确定性算法，精度检查和计时一致。
- [Cosmos3-Edge](../../src/embodied/models/cosmos3_edge/AGENTS.md) 使用 OpenWAM 的 `single_system/vanilla`。这组数据只评价该组合，不能代表 NVIDIA Cosmos Framework 的 Cosmos3-Nano DROID 配方。
- 在线计时从预热后首次取批到最后一次更新完成。对稠密 Adam 系列优化器，在窗口外读取状态步数和参数摘要，要求活跃参数更新次数符合计划且全局有权重变化。窗口内按模型统计有效动作坐标、动作步或视频帧，逐步证据见各轮 rank 文件。监测计数有少量开销。条件更新、动态参数组和其他优化器需另行适配。
- GR00T 两端原生采样与调度可能不同。仅测性能时精度为 `not_run`，不计算跨框架加速比。诊断与计时使用不同进程，未隔离文件权限，不能据此认定收敛、策略成功率或 Agent 正式成绩。
- 需要排查分布式后端时可显式使用 `--track backends`，沿用双卡 Torch 与 Hyper FSDP2 计划。

## 多卡梯度、断点与收敛对照

在 `embodied/` 下单独运行 `--track backends --phase continuity`。默认比较同一配方的 Torch 和 Hyper FSDP2，按计划选卡，固定顺序取样，每卡每步累积两个微批。默认 32 步，在中点保存。诊断有额外同步、张量读取和文件写入，不能作为吞吐测量。

```bash
# 单进程 CPU 检查，不产生多卡规约结论
python -m benchmarks.training.suite --track backends --phase continuity --models smoke \
  --steps 128 --split 96 --target 0.05 --output outputs/replay-cpu

# 两卡合成样本，首步各卡的有效监督数为 [1, 3] 和 [2, 4]
python -m benchmarks.training.continuity benchmarks/training/configs/smoke_fsdp.yaml \
  --steps 128 --split 96 --target 0.05 --grad-atol 1e-6 --output outputs/replay-mask

# 真实模型使用已有双卡计划。将临时目录指向本机容量充足的文件系统
export ASCEND_RT_VISIBLE_DEVICES=0,1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
python -m benchmarks.training.suite --track backends --phase continuity --models groot pi05 \
  --steps 128 --split 96 --accumulation 2 --scratch /dev/shm --output outputs/replay-vla
python -m benchmarks.training.suite --track backends --phase continuity --models openwam_alpha fastwam \
  --steps 12 --split 8 --accumulation 2 --scratch /dev/shm --output outputs/replay-wam
```

- **梯度规约和累积**。第一步用每卡一份完整模型，逐微批清空梯度，按全局监督总量加权反向，显式 SUM 后除以卡数，再在 CPU 上累加各卡对应的第 0 维分片。两个后端分别在每次反向完成、裁剪之前逐元素对照累计梯度。检查仅覆盖首个更新的所有微批。参考模型须能单卡执行前反向，各卡活跃参数集合须一致。
- **断点恢复**。在完整更新边界保存后继续训练。另起进程组从该断点恢复到同一总步数。在边界和终点逐卡严格比较模型、Adam 两阶矩、计数、参数组和随机状态。连续训练与续训的每一步都严格核对输入、窗口、监督数、损失和梯度范数。仅覆盖相同后端、相同卡数恢复。
- **收敛对照**。全程按步比较两个后端的损失、梯度范数和 WAM 视频、动作损失。报告首尾各 `max(1, 步数 // 4)` 步均值。可为单个模型预设 `--target` 作为末段平均总损失上限，超过即失败。未设目标时只判断一致性，不要求损失单调下降。训练曲线不能证明验证集精度或 LIBERO 成功率。
- **确定性算法**。在 continuity 阶段，NPU 的 OpenWAM-α 和 FastWAM 默认开启确定性算法，其他计划默认关闭。显式传入 `--deterministic` 时，参考、训练、恢复三个阶段均调用 `torch.use_deterministic_algorithms(True)`，遇到不支持的算子应检查日志。使用不同算法的结果分开保存。使用 `--no-deterministic` 复查非确定性路径。该设置不影响性能测试和普通训练。
- **判定与资源**。默认零容差。梯度参考用 `--grad-atol/--grad-rtol`，后端曲线用 `--atol/--rtol`，按绝对容差加相对容差乘参考绝对值判定。摘要和断点重放始终严格相等。全局 batch 按每卡微批大小、卡数和累积次数重算。临时目录需容纳每次累积后的全量梯度及两个后端的分片断点，大模型建议预留百 GB 以上并核实可用内存。正常退出自动清理，默认放在结果目录内。
- **报告**。suite 汇总到 `results.csv`，每个模型的 `continuity/` 下有生效配置 `spec.json`、结果 `continuity.json` 和各阶段日志。单计划入口直接写到指定目录。先查 `status`、`reason` 或 `differences`。每个后端的 `replay.restore`、`replay.curve`、`replay.final` 分别标记恢复状态、重放曲线和终点状态是否相同。按 rank 查看 `rank-*.json` 与 `curve-*.jsonl`。只有 `matched` 返回零。报告中的 `quality_verified` 仍为 false。

### 2026-12-25 昇腾实测

基于 `feat/embodied-standalone` 的 `dc698613` 及本轮 benchmark 修改。使用同一工作区的 HyperParallel 1.2.0.dev0、PyTorch 2.10.0、torch_npu 2.10.0.post7 和 Ascend 910。四个 SFT 配方均为两卡、每卡微批 1、累积 2 次、全局 batch 4、种子 42。VLA 沿用默认算法，WAM 使用 `--deterministic`。表中是训练总损失的首尾四分之一均值，未设真实模型的收敛阈值。

| 模型 | 总步数 / 断点 | 首段 → 末段 | 两后端逐步损失最大绝对差 | 首步各微批梯度相对未分片参考的最大绝对差 |
| --- | --- | --- | --- | --- |
| GR00T N1.7 | 128 / 96 | 1.161851 → 1.252554 | 0 | 0 |
| π0.5 | 128 / 96 | 0.613357 → 0.271993 | 0 | 0 |
| OpenWAM-α | 12 / 8 | 0.648015 → 0.265421 | 0 | 0 |
| FastWAM | 12 / 8 | 0.644265 → 0.209495 | 0 | 0 |

表中四组均在零容差下通过。各后端在断点处以新进程组恢复，重放的每步记录及终点模型、Adam 状态全部对齐。两套 WAM 的 12 步确定性复测将 Torch 与 Hyper 分别放在两组同型号双卡上并行执行，共用同一份未分片参考，仅比较精度。

**默认算法下的反例**。两套 WAM 在 BF16 视频 `patch_embedding.weight` 上出现少量梯度差异。OpenWAM-α 首步最大绝对差约 1.91e-6，两端总损失从第 9 步开始不同，最大绝对差约 6.57e-4。FastWAM 首步最大绝对差约 2.38e-7，12 步损失相同。两者的断点恢复瞬间均对齐，但 OpenWAM-α 两后端和 FastWAM 的 Hyper 后端在续训终点有 Adam 状态摘要不同。独立复跑 FastWAM 的未分片参考也观察到单个梯度元素变化。这些结果均保留零容差失败判定，不能仅凭损失相同认定正确。

**带目标的合成测试**。两卡累积 2 次和四卡累积 3 次都在第 96 步恢复至 128 步。末段平均损失分别为 0.000240 和 0.000194，均低于预设 0.05。对未分片参考的梯度最大绝对差分别为 0 和 5.96e-8，预设绝对容差 1e-6。真实模型中 GR00T 的末段均值更高，短程对齐不能说明已收敛。

## GR00T 留出验证

在 `embodied/` 下运行。以下示例使用两张昇腾卡、GR00T 权重、Cosmos 处理器和完整 LIBERO Spatial 数据。各模式从相同初始权重开始，固定种子 42、微批 1、累积 2 次、全局 batch 4，默认使用 Hyper FSDP2。另可传入 `--backend torch`。用 `--accumulation` 控制每次更新的微批数，用 `--export-steps 250 1000` 在指定步数保存可独立重载的策略。固定窗口实验要求全局 batch 4，留出窗口数须能被进程数整除。顺序对照与随机对照均使用相同的训练窗口集合。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
for mode in sequential shuffle; do
  python -m torch.distributed.run --standalone --nproc-per-node=2 \
    -m benchmarks.training.convergence --mode "$mode" --steps 1000 \
    --interval 100 --draws 2 --output "outputs/groot-$mode"
done
```

- 默认 `shuffle` 每个 epoch 重新打乱训练窗口，`sequential` 按帧序读取。诊断可改为 `fixed_noise` 重复前四个窗口并重置每步随机流，`fixed` 保留随机性，`small` 在前 32 个窗口上循环。过拟合诊断仅检查能否学会特定样本。
- 按任务各留出最后一条完整轨迹。验证使用每条轨迹的起点和四分之一、二分之一、四分之三位置。逐步检查训练数据未读到留出轨迹。训练与验证共用原始数据集发布的归一化统计。这是开发集诊断，不能代替独立的隐藏测试集。
- 预处理验证窗口时关闭训练裁剪和状态丢弃，独立检查动作归一化、掩码、填充和机器人编号。每次验证重用同一组输入和随机种子，按有效动作坐标数加权汇总流匹配损失，结束后恢复训练随机状态。两组实验应核对 `spec.json` 中的留出窗口和初始验证损失一致。
- `training.jsonl` 包含每步的实际轨迹和帧号，`loss.json` 保存训练首尾段均值和各次验证的逐样本结果。核对最后一次验证的步数与计划相同。多步训练观察验证集趋势，成功率需另做 LIBERO 闭环评测。

### 2026-12-26 策略有效性复测

在 LIBERO Spatial 上复用原基线的 10 个任务、种子 42–51、10 步静置和 280 步上限。每回合首个动作前重设策略随机种子，核对任务指令、双相机图像、机器人状态与步数上限。两份正向对照分别为 [LeRobot π0.5](https://huggingface.co/lerobot/pi05_libero_finetuned_v044) 和 [NVIDIA GR00T Spatial](https://huggingface.co/nvidia/gr00t17-lerobot-libero_spatial-640)。在每任务仅测种子 42 的 10 回合中，两者各成功 10 次，说明当前仿真与 GR00T 控制链路可以完成任务。

自训 GR00T 使用 WorldTrainer、Torch、微批 1、学习率 0.0001、打乱采样和同一初始权重。下表的闭环两列只比较种子 42，每个任务 1 回合。执行步数指在获取新观测重新预测前播放的动作数。训练动作窗口保持 40 步。

| 全局 Batch | 卡数 × 累积 | 更新步数 | 训练窗口 | 留出 Loss | 首动作 MAE | 夹爪正确率 | 执行 40 步 | 执行 16 步 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 × 1 | 4,000 | 4,000 | 1.277554 | 0.493225 | 55.00% | 0/10 | 0/10 |
| 4 | 1 × 4 | 1,000 | 4,000 | 0.871337 | 0.382587 | 71.25% | 0/10 | 0/10 |
| 16 | 8 × 2 | 250 | 4,000 | 0.371897 | 0.195338 | 96.25% | 0/10 | 0/10 |
| 16 | 8 × 2 | 1,000 | 16,000 | 0.157580 | 0.133368 | 97.50% | 未测 | 2/10 |
| 16 | 8 × 2 | 1,500 | 24,000 | 0.139669 | 0.124112 | 100.00% | 0/10 | 2/10 |

前三组和此前双卡 Hyper 的打乱组在前 4,000 个窗口中逐组核对了轨迹与帧，均有 940,247 个有效动作坐标。此前 Hyper 留出 Loss 为 0.833070。跨卡数对比还改变了各卡随机流及梯度汇总方式，不能据此将收益全部归于 Batch。单卡 Batch 1 和 4 的比较也包含固定窗口预算下更新次数的差异。

**100 回合结果**　Batch 16 第 1,500 步权重按 16 步执行，成功 11/100。按任务编号 0–9 的成功数依次为 1、2、0、2、1、0、1、3、1、0，各任务 10 回合。100 个初始观测摘要互不重复，均与此前两端 Batch 1 的 0/100 结果逐一匹配。上表该配置的 2/10 已包含在 11/100 内。训练配方、训练量和执行步数共同变化。该策略已完成部分任务，仍不足以作为稳定策略。留出首动作夹爪正确率仅评测固定的 40 个窗口、每窗口 2 次，无法判断整段抓取与放置是否稳定。

以下命令复跑训练并按原基线的逐回合种子规则评测。输出目录须为新目录。使用单卡仿真时耗时较长，可按任务分片并为每个分片指定独立输出。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
python -m torch.distributed.run --standalone --nproc-per-node=8 \
  -m benchmarks.training.convergence --backend torch --mode shuffle \
  --steps 1500 --accumulation 2 --interval 100 --draws 2 \
  --export-steps 250 1000 1500 --output outputs/groot-b16
ASCEND_RT_VISIBLE_DEVICES=0 python - <<'PY'
from pathlib import Path
import torch
from accelerate.utils import set_seed
from benchmarks.training.groot import write
from benchmarks.training.groot_worker import simulate
from embodied.evaluation.reload import reload_model

set_seed(42)
path = Path("outputs/groot-b16/step-1500/export").resolve()
device = torch.device("npu:0")
model = reload_model("groot_n17", path, n_action_steps=16).to(device)
result = simulate(model, path, device, dict(tasks=list(range(10)), episodes=10), 42)
result["n_action_steps"] = model.chunk_inference_spec().execution_steps
write(path.parent / "libero-h16.json", result)
PY
```

单独运行 `python -m embodied.evaluation.libero` 可用 `--n-action-steps 16` 覆盖 GR00T 执行步数。省略时沿用导出配置。该通用入口在启动时设置随机种子，逐回合配对请使用上面的 `simulate`。

<a id="groot-ddp"></a>

### 2026-12-26 GR00T 双端 DDP 配对复测

**LeRobot 和 WorldTrainer 在 LIBERO Spatial 上各成功 18/100，100 对回合的成功判定、步数和奖励逐一相同。** 相同的 18 对成功、82 对失败。WorldTrainer 与 LeRobot 的成功率差从下节的 −8 个百分点变为 0 个百分点。

本轮固定下节的 GR00T N1.7 权重、LeRobot `b07adcc5`、LIBERO Spatial 训练窗口、优化器和仿真设置，将 WorldTrainer 的并行策略从 Torch FSDP2 切换到 Torch DDP。两个训练作业各用 8 张昇腾卡，每卡微批 1，累积 2 次，全局 Batch 16。固定学习率 0.0001，各做 1,500 次优化器更新。LeRobot 保留原生训练循环，关闭调度器，按有效动作坐标数调整微批权重。双方均在 CPU 归一化，按窗口位置设置预处理和前向随机种子。

WorldTrainer 使用 DDP 的 `no_sync()` 包住首个微批的前向与反向，在最后一个微批同步梯度，然后对完整梯度做一次范数裁剪。每张卡保留完整模型和优化器状态。原有 FSDP2 路径仍为默认值，分片规约和裁剪顺序与 DDP 有别。

另做 8 卡 4 步对照，保持 WorldTrainer DDP 及其他训练条件不变，只将同步时机改成每个微批都同步。首步抽查梯度最大绝对差为 9.09×10⁻¹³，第 3 步全局加权 Loss 开始出现 1.24×10⁻⁵ 的绝对差。同步时机足以改变数值轨迹。该短测没有单独量化 FSDP2 分片规约、裁剪和其他因素对成功率的贡献。

两端独立读取的 24,000 个窗口和 5,660,746 个有效动作坐标匹配。1,500 步的输入摘要、噪声、扩散时间步、Loss、梯度范数以及抽查的梯度、参数和 Adam 两阶矩均一致。前后各 375 步的加权平均 Loss 分别为 0.792698 和 0.175774。独立导出、重载后，1,030 个命名参数张量的摘要全部相同。留出 10 条完整轨迹，每条取 4 帧，每帧采样 2 次，80 条结果逐条相同。留出 Loss 为 0.155090，首动作 MAE 为 0.141140，首动作夹爪准确率为 97.5%。

| 每个任务成功次数（各 10 回合） | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 合计 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LeRobot DDP，两轮相同 | 2 | 2 | 2 | 0 | 1 | 3 | 1 | 3 | 3 | 1 | 18 |
| WorldTrainer DDP | 2 | 2 | 2 | 0 | 1 | 3 | 1 | 3 | 3 | 1 | 18 |
| WorldTrainer FSDP2，上一轮 | 4 | 3 | 1 | 0 | 0 | 0 | 1 | 0 | 1 | 0 | 10 |

100 对初始观测和指令逐对匹配，且每端有 100 个不同的初始观测摘要。沿用预设的 ±5 个百分点等价界限。由于未出现单边成功，按任务内配对重采样得到的区间退化为零。另将两类单边成功率各自的 95% Clopper–Pearson 区间作差，按独立回合假设得到保守的 90% 区间 [−3.62, +3.62] 个百分点。结论限于本轮固定训练种子和评测集，未覆盖多种子重训、其他任务集或 FSDP2。18% 反映这份训练配方的实际成功率，不能代表官方发布策略的成绩。

完整实验以独立脚本采集逐步梯度和优化器抽样，仿真按任务并行。下方仓库入口使用同一训练器和配方，两端各做 8 卡 4 步复跑，逐卡复现了完整实验前 4 步的样本、输入、随机采样、Loss 和梯度范数。另用完整实验的两份终点权重核对 80 条留出结果，并复现任务 7 的前两对回合。

在 `embodied/` 下复跑，按[准备说明](../../QUICKSTART.md)设置 `ASSET_ROOT`，使用已安装 LeRobot、Accelerate、hf-libero 和 MuJoCo 的环境。以下命令在同一组卡上依次执行两个独立作业，需使用新输出目录。

```bash
set -e
for role in lerobot worldtrainer; do
  ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
    python -m torch.distributed.run --standalone --nproc-per-node=8 \
    -m benchmarks.training.groot_ddp "$role" --root outputs/groot-ddp --steps 1500
done
python -m benchmarks.training.groot_ddp verify --root outputs/groot-ddp
ASCEND_RT_VISIBLE_DEVICES=0 python -m benchmarks.training.groot_ddp evaluate \
  --root outputs/groot-ddp --output outputs/groot-ddp-eval
```

也可分配互不重叠的两组卡同时训练，共用同一个 `--root`。各进程逐步核对对端已写完的记录，发现差异会记录 `mismatch.txt` 并中止。顺序运行时，第二个作业逐步读取第一个作业的记录。`verify` 检查八个 rank 的完整记录和终点摘要，`evaluate` 再从两份导出独立重载并校验参数。普通训练入口的 `--backend torch --strategy ddp` 只切换并行方式，复现本次采样和权重设置需使用上面的专用入口。

评测默认串行执行两端的 10 个任务，每项 10 回合，每 16 步重新预测，种子 42–51，每回合最多 280 步。可追加 `--tasks 7 --episodes 2` 做小规模联调。结果在 `comparison.json`。仅一方成功或留出结果不一致时命令返回失败。若 `both_observed_success=false`，即使回合判定相同也不能说明两边都能完成任务。

### 2026-12-26 LeRobot 与 WorldTrainer 同配方训练及策略对照

**单卡累计 16 次的 100 步对照通过。多卡末段 Loss 接近，逐步数值有差异。100 对回合未能证明策略等价。** 本次比较从相同基础权重重新训练的两份 GR00T N1.7 策略，和上文已发布的微调权重、历史 11/100 实验分开统计。

使用 HyperParallel `51b6aa76` 和 LeRobot `b07adcc5`。两端各用 8 张昇腾卡，微批 1，累积 2 次，全局 Batch 16。固定学习率 0.0001，梯度裁剪上限 1。LeRobot 原生循环使用 Accelerate DDP，WorldTrainer 使用 Torch FSDP2。LeRobot 按微批计步，3,000 个微批对应每端 1,500 次优化器更新。为统一目标，LeRobot 停用默认学习率调度，并在原生反向前按全局有效动作坐标数调整微批权重。每个微批 Loss 的乘数为 16 × 本微批有效坐标数 / 本次更新的全局有效坐标数，之后由累积和数据并行取平均。

两端按种子 42 打乱训练窗口。按全局窗口位置分别重设预处理和前向随机种子，核对 24,000 个窗口的轨迹、帧、输入摘要、噪声和时间步，全部匹配，共 5,660,746 个有效动作坐标。另用单卡各累积 16 次进行独立对照，100 步的 Loss、梯度范数、抽样梯度和 Adam 两阶矩均零差异，终点 1,030 个命名参数张量的摘要全部一致。多卡首步梯度范数相差 2.98×10⁻⁸，第 2 步开始出现 Loss 差异。多卡终点两端 493 个冻结参数保持一致，537 个可训练参数的摘要均不同。

| 指标 | LeRobot | WorldTrainer |
| --- | ---: | ---: |
| 前 375 步加权训练 Loss | 0.792698 | 0.839324 |
| 后 375 步加权训练 Loss | 0.175774 | 0.177446 |
| 留出 Loss | 0.155090 | 0.148980 |
| 首动作 MAE | 0.141140 | 0.131823 |
| 首动作夹爪准确率 | 97.5% | 100% |
| Spatial 成功回合 | 18/100 | 10/100 |

以 LeRobot 为基准，WorldTrainer 末段训练 Loss 高 0.95%，留出 Loss 低 3.94%。两项均落在本次探索性 5% 相对差范围内。闭环每 16 步重新预测，10 个任务各 10 回合，种子 42–51，静置 10 步，上限 280 步。100 对回合的初始观测和指令均匹配，双方都成功 4 次，仅 LeRobot 成功 14 次，仅 WorldTrainer 成功 6 次，双方都失败 76 次。

WorldTrainer 成功率低 8 个百分点。固定任务，按任务内的回合对有放回抽样 100,000 次，差值的 90% 区间为 [−15, −1] 个百分点，未落在仿真前选定的 ±5 个百分点等价范围内。双侧精确 McNemar 检验 p = 0.115，尚不足以认定差异在 5% 水平显著。任务 5 和 7 上 LeRobot 各成功 3 次，WorldTrainer 均未成功。两端仅各训练一个种子，并行方式也不同，当前无法将差异归因于训练框架本身。

### 单卡原生训练对照

使用上文 `--models groot --track native --phase accuracy --device npu`。LeRobot b07adcc5 的设备名单未包含 NPU，适配器只在 GR00T 工作进程中补充设备可用性检查，仍核对 Accelerate 实际设备。Cosmos 处理器从本地资产目录解析。两端使用相同的顺序窗口，独立读取原始轨迹。诊断时双方在 CPU 上归一化动作，在预处理和前向前分别重置随机状态，以对齐随机裁剪、状态丢弃、扩散噪声和时间步。原生计时保留 Accelerate 自身的数据搬运行为。上游和 WorldTrainer 共用 LeRobot 的模型和处理器实现，该对照无法排除共享实现的错误。

### 2026-12-25 精度复测

以 `4a0c7a8e` 和本轮修改为基点，使用同工作区 HyperParallel、LeRobot b07adcc5 和本地 GR00T-N1.7-3B。单卡原生两步对照返回 `sampled_match`，每步输入、损失、537 个活跃参数的更新记录与 493 个冻结参数摘要一致。

以下为昇腾双卡 Hyper FSDP2 的单种子实测。可训练集合有 51,778 个窗口，每组验证都使用 10 条留出轨迹、40 个窗口，每窗口两次固定噪声采样。初始验证损失为 1.286742。训练损失取首尾各四分之一段均值。

| 模式 | 步数 | 实际训练轨迹数 | 训练损失首段 → 末段 | 最终验证损失 |
| --- | ---: | ---: | ---: | ---: |
| 固定四窗口及随机流 | 200 | 1 | 0.291544 → 0.000012 | 1.777130 |
| 固定四窗口 | 200 | 1 | 1.009701 → 0.614183 | 1.275163 |
| 循环前 32 个窗口 | 500 | 1 | 1.162609 → 0.856048 | 1.245607 |
| 顺序 | 1000 | 34 | 1.199747 → 1.251809 | 1.416790 |
| 打乱 | 1000 | 421 | 1.191463 → 0.822898 | 0.833070 |

打乱训练在 10 条留出轨迹上的末步验证损失均低于初始值和同训练步数的顺序组。每组取 4000 个窗口，实际有效动作坐标数会随轨迹末尾填充比例变化。此次只比较学习趋势，不用于比较速度。GR00T 普通训练默认打乱窗口，旧版顺序断点续训需显式设置 `--set training.shuffle=false`。

**WAM 回归**。单卡上固定输入、权重和输出梯度，使用 48 输入通道、3072 输出通道、卷积核与步长均为 (1, 2, 2) 的 Conv3D，分别重复 100 次。输入空间为 24×20 和 14×28 时，非确定性模式下 BF16 权重梯度分别有 99 和 67 次不同于首轮，确定性模式均为 0 次。该差异可在没有集合通信时出现。两套 WAM 未传确定性参数的双卡复测均通过，训练 4 步，第 3 步保存并由新进程重放第 4 步。
