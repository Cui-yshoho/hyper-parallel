# Hyper 具身模型训练方案

[项目导航](../README.md) · [总体计划](MASTER_PLAN.md) · [动态参考库](REFERENCES.md) · [首批实验](#六具身训练-rsi-研究计划)

## 一、背景与参考资料

本方案面向具身模型的**预训练（PT）和监督微调（SFT）**，覆盖数据处理、训练、策略导出与测评。在线强化学习作为后续扩展，本阶段不展开。

### 1. 模型类型与代表模型

**具身智能**面向智能体通过感知和动作与环境交互，是本方案的应用方向。

**世界模型**（World Model，WM）学习环境状态及其变化，用于未来预测、仿真或规划；它可以服务于具身智能，也可以用于视频生成等任务，并不一定输出机器人动作。

**VLA**（Vision-Language-Action，视觉语言动作模型）根据图像、语言指令和机器人状态生成动作。

**WAM**（World-Action Model，世界动作模型）将未来世界预测与动作生成结合起来。不同模型可以联合生成视频和动作，也可以仅在训练时利用视频监督，推理时直接输出动作。

| 类型 | 代表模型 | 主要特点 |
|---|---|---|
| VLA | [π0.5](https://github.com/Physical-Intelligence/openpi) | 根据视觉、语言和状态，通过 flow matching 生成动作块 |
| VLA | [GR00T N1.7](https://huggingface.co/docs/lerobot/groot) | 组合视觉语言骨干与动作 Transformer，支持不同机器人形态，已有 LeRobot 接入 |
| WAM | [FastWAM](https://github.com/yuantianyuan01/FastWAM) | 训练时联合学习视频与动作，基础推理路径省去未来视频生成 |
| WAM | [OpenWAM-α](https://github.com/OpenWAM-Official/OpenWAM) | 视频 DiT 与 ActionDiT 通过联合注意力学习未来视频和动作，在约 6,400 小时的人类第一人称与机器人数据上预训练 |

WAM 将世界建模与动作学习结合起来，是两者的交集；VLA 则不一定显式预测未来世界。因此，框架支持视频生成或世界模型训练，仍需进一步核查其动作训练、策略导出和环境评测能力。

VLA、WAM 描述模型能力，PT、SFT 描述训练阶段。**同一类模型可能采用不同训练目标；不同训练阶段也可能复用相同的训练循环。**

### 2. 代表框架与参考内容

| 框架 | 主要定位 | 本方案参考内容 |
|---|---|---|
| [LeRobot](https://github.com/huggingface/lerobot) | 机器人学习框架，连接数据、策略训练、推理与评测 | Policy／processor 接口、机器人数据、动作处理与策略资产 |
| [Dexbotic](https://github.com/dexmal/dexbotic) | 覆盖 VLA 预训练、微调、推理与评测的开发工具箱 | 实验配置、混合监督，以及复用 HF Trainer 的方式 |
| [OpenWAM-Infra](https://github.com/OpenWAM-Official/OpenWAM) | OpenWAM-α 所属项目的模块化训练、推理与评测基础设施 | OpenWAM-α 的官方数据处理、视频／动作联合目标、预训练权重微调、部署与评测 |
| [RLinf](https://github.com/RLinf/RLinf) | 面向具身与 Agent 的 RL 基础设施，也提供独立 SFT 路径 | 具身模型的分布式 SFT、评测接入及后续 RL 衔接 |
| [VeOmni](https://github.com/ByteDance-Seed/VeOmni) | 多模态与生成模型分布式训练框架 | [Cosmos3-Nano SFT](https://github.com/ByteDance-Seed/VeOmni/pull/1463)：采用 SeedOmni 模块组合，参考其条件编码与在线／离线缓存训练；该路径主要提供视频训练参考 |
| [NeMo Automodel](https://github.com/NVIDIA-NeMo/Automodel) | 模型分布式训练框架，已提供具体 WAM 接入 | [Praxis-1](https://github.com/NVIDIA-NeMo/Automodel/pull/4730)：通过 `TrainWAMFinetuneRecipe` 实现视频／动作联合目标、FSDP2 + EP、全量／LoRA 微调、导出与 LIBERO 评测；尚未覆盖 TP／CP／PP，断点恢复仍有显存限制 |
| [FSDPTurbo](https://gitcode.com/Ascend/FSDPTurbo)／[FSDPTraining](https://gitcode.com/Ascend/FSDPTraining) | 并行加速库与配套训练框架，提供图像／音视频生成配方 | [FLUX.3](https://gitcode.com/Ascend/FSDPTraining/blob/main/examples/flux3_image_klein/README.md) 与 [MiniMax-H3](https://gitcode.com/Ascend/FSDPTraining/blob/main/examples/minimax_h3/README.md)：参考模型结构与目标、数据适配、训练编排及并行能力的分工；现有这些配方不包含机器人动作训练与闭环评测 |

本方案结合这些框架的接入经验，**保留官方模型、数据处理与 processor 的语义，使用 Hyper 承载分布式训练和运行管理**。优先复用 Hyper 现有 Trainer，通过模型与数据适配、必要的扩展接口完成 Recipe，保持上游训练目标和损失语义。具体选择由模型的实际调用链决定；随着实现与验证逐步迭代，再判断哪些能力应提取为公共组件、是否需要新增具身 Trainer。

## 二、开发路线

**数据处理沿三套 Reader 演进。** [LeRobot Reader、Official Reader、Hyper Reader 架构图](DATA_PIPELINE.md#三套-reader-如何切换)分别对应通用基线、模型官方正确性与性能对照、自研深度优化实现。保留旧配方的默认行为，后两个后端按模型分阶段接入。

**优先复用已有 Trainer 完成具身训练，将稳定的能力纳入 Hyper 现有公共组件。新增模型优先通过配置接入。**

以四个代表模型驱动开发，按需求差异逐步推进：

| 阶段 | 模型 | 验证目标 |
|---|---|---|
| 第一轮 | GR00T N1.7 | 优先复用 LeRobot 接入，接通 VLA 的数据／processor、动作训练、策略导出与评测 |
| 第一轮 | OpenWAM-α | 从官方预训练权重出发，接通下游 SFT、策略导出与 LIBERO 评测，检验视频／动作联合训练及官方组件接入 |
| 第二轮 | π0.5 | 用不同 VLA 结构和处理流程检验首轮公共接口 |
| 第二轮 | FastWAM | 检验另一种 WAM 的视频／动作联合目标，以及训练和推理路径的差异 |

1. **完成首轮 Recipe**：先完成 GR00T N1.7，再接入 OpenWAM-α 的下游 SFT。各自优先基于已有 Trainer 走通数据、训练、策略导出与评测，保留上游模型与数据处理方式；对已有训练流程的扩展保持最小必要范围。OpenWAM-α 首轮使用公开预训练权重，以 LIBERO 为评测入口；大规模预训练留作后续扩展。
2. **检验与扩展边界**：比较首轮 Recipe 的共性与差异，再通过 π0.5 和 FastWAM 检验可复用接口。明确哪些逻辑属于模型、哪些属于具身任务、哪些由 Hyper 公共能力承载，再按实际需求扩展 PT 等训练阶段。
3. **收敛具身训练的公共组件**：将可复用的数据和 batch 处理、损失归约、优化器接入和并行策略放入 Hyper 现有目录。模型默认通过配置组合已有组件，上游接口的适配由模型接入层承载。多个模型出现独立的训练循环需求时，再评估新增 Trainer。

GR00T N1.7 和 OpenWAM-α 已验证下游 SFT、策略导出和 LIBERO 闭环。首轮整合将共享能力拆入 Hyper 现有组件，用配置组合 LeRobot 或 OpenWAM 官方实现。第二轮模型将检验这些接口能否支持更多 VLA 和 WAM。

首个 Recipe 以昇腾 NPU 为目标，具体接入边界与验收顺序见 [GR00T N1.7 Recipe](groot-n17-recipe.md)。

## 三、接入现有训练流程

训练时选择模型的 YAML 配置，在 `model.loader` 下填写权重等模型资产，在 `dataset` 下填写训练数据。四份具身配方通过 `models.embodied.build_embodied_model` 接入已有 VLM/DiT Trainer。该入口校验初始化 dtype 和数据并行拓扑，再调用 `materialize_model` 完成构建、权重恢复、训练准备和 forward 适配，随后接入 FSDP。固定样本数的 DataLoader 使用 `SampleCollator` 保留样本顺序和计数，配方指定组批后的模型输入格式。

GR00T 和 π0.5 通过 `models.embodied.build_lerobot_policy_model` 复用 LeRobot 注册表和原生特征解析，配置读取也由模型构建模块负责。LeRobot 图像轴标签修正在数据层读取 metadata 时完成。公共 `PolicyTrainingModel` 适配 forward，processor 仍由数据目录构建。损失组件直接读取上游的 tuple、字典或对象输出。GR00T、π0.5、FastWAM 和 OpenWAM 的模型目录均已删除 `modeling.py`。FastWAM 通过公共组件配置参数冻结、checkpoint 别名和原生方法替换。OpenWAM 的原生 checkpoint 工厂、训练初始化、目标调用和条件编码通过公共组件组合，配方保留上游入口及模型参数。

π0.5 使用 reader 的原生浮点图像转换和 LeRobot 重命名 processor，动作监督计数直接取 action 的 batch 与时间维。FastWAM 使用公共 VideoActionProcessor 对接上游分组 processor，采样偏移由公共窗口函数生成。FastWAM 和 OpenWAM 的相机拼图均由 CameraCanvas 按配方中的矩形布局组装。π0.5 和 FastWAM 的模型目录已删除 `data.py`。

| 模型 | Hyper 接入点 | 主前向和损失 |
|---|---|---|
| GR00T N1.7 | VLM 的 `get_batch` 堆叠 LeRobot 样本并调用 processor，返回 `(model_inputs, loss_inputs)`。 | GR00T 计算原生动作损失。VLM 统计 `action_mask`，沿用有效坐标计数归约。 |
| OpenWAM-α | LeRobot reader 和 `TrajectoryWindow` 读取并转换轨迹窗口，`DiTBatch` 提供组批数据，条件模型调用上游输入编码。 | OpenWAM 在原有 FSDP 根模块内计算视频和动作联合损失，DiT 通过 `ModelOutputLoss` 读取结果。 |

OpenWAM 通过公共 `materialize_model` 调用配置指定的上游构建工厂。构建工厂使用 `weights_required=false`，后续权重阶段独立调用原生严格加载方法。配置显式列出 dtype/device 放置、训练模式、冻结、噪声 scheduler 和 forward runtime 初始化方法，由 `initialize_model` 在分片前按序执行。优化器和学习率调度由 Hyper Trainer 管理。`ArchitectureTrainingModel` 调用原生 `compute_loss`，保留 `architecture.*` checkpoint 参数名。配方中的优化器工厂继续使用上游参数分组和 AdamW 设置，参数顺序沿用上游。

OpenWAM 的公共条件组件 `EncodedCondition` 复用 checkpoint 内已冻结的文本编码器和 VAE。DiT 在禁用 autograd 的条件阶段执行编码，编码器按配置移回 CPU。OpenWAM 的时间步采样、加噪和联合损失仍由原有主前向负责。

2026-12-01 的 OpenWAM 组件收敛通过 66 项 CPU 单测，并使用上游 CPU 缩小架构进行新旧实现对照。视频与动作损失权重分别为 `(1, 1)`、`(0.5, 2)`、`(0, 1)`，每组执行两次优化器更新并重载优化器状态，loss、梯度和更新后参数均逐位一致。验证覆盖原生目标调用和参数分组，完整权重、多卡和闭环评测等待后续复跑。可选的 `Target` 工厂保持延迟构建，条件编码器在模型恢复后绑定，优化器在分片后获取参数。

两个模型共用 LeRobot v3 reader，reader 按字段和源帧偏移读取窗口。GR00T 从 policy 配置推导动作偏移。OpenWAM 的训练 YAML 通过 `TrajectoryWindow` 指定视频采样、相机布局以及 EEF10 动作和状态的归一化与槽位映射。OpenWAM 数据目录需要包含上游生成的 `meta/libero_normalization_stats.npy`，训练直接读取这份统计。官方 reader 仍可用于导出和基线对照。

回归覆盖 GR00T 单卡 LeRobot 基线、两卡梯度累积、OpenWAM 固定样本及两卡 FSDP。固定样本对比 loss、梯度范数和抽样参数更新。

## 四、共用 LIBERO 闭环评测

四个模型的导出统一使用 `python -m scripts.export_policy MODEL`，各模型的资产参数可通过 `MODEL --help` 查看。导出目录保存模型对应的原生权重及处理配置，评测统一使用 `python -m scripts.eval_libero --model MODEL`。

用同一个命令评估 GR00T 和 OpenWAM 导出的策略。运行环境需要 LeRobot 的 LIBERO 集成、`hf-libero`、模拟器资产和 MuJoCo 渲染后端。OpenWAM 额外需要官方推理实现及其 `benchmarks` 模块可导入。

```bash
python scripts/eval_libero.py --model openwam_alpha \
  --policy-dir /path/to/exported-policy --device npu:0 \
  --suite libero_spatial --task-ids 0 --episodes 1 --seed 42 \
  --output /path/to/libero-result.json
```

评测接入由各模型的 `recipes/libero_eval.yaml` 声明，四个模型目录已移除 `evaluation.py`。公共入口通过评测配置发现模型并构建策略。`LeRobotLiberoPolicy` 负责 LeRobot 策略和 processor，`ActionChunkPolicy` 管理预测动作队列，`VideoActionPredictor` 复用公共轨迹 processor 与相机画布，`ObservationMappedPolicy` 映射模拟器字段，`ManagedServicePolicy` 管理原生推理服务。warmup 和 suite 步数上限记录在评测配置中。

本轮评测收敛通过 81 项相关 CPU 单测。FastWAM 使用真实上游 processor、发布统计和替身推理输出，对照原评测适配的 2 个 episode、46 个动作及 6 次推理输入，结果逐位一致。服务管理通过轻量真实子进程 smoke，覆盖 readiness token 校验、动作转发、退出及重复 close。完整模型权重下的 LIBERO 闭环效果仍待复跑。

评估 GR00T 时把 `--model` 换成 `groot_n17`。评测命令会在本机启动并关闭 OpenWAM 官方推理服务，可用 `--deploy-config` 指定推理设置。入口统一选择任务、初始化环境、传入观测并执行策略动作，输出按任务、任务组和整体汇总的成功率。默认使用同一套环境初始化和任务步数。调试时可以用 `--max-steps` 缩短 rollout。

评估 π0.5 时使用 `--model pi05`，将 `--policy-dir` 指向本地微调 checkpoint 目录，并保留原始 processor 配置和归一化统计。用 `--tokenizer-dir` 指定本地 PaliGemma tokenizer 目录，或将它放在策略目录的 `tokenizer/` 下。π0.5 和 GR00T 共用 LeRobot 的 processor 和 LIBERO 动作桥接。[LeRobot LIBERO 微调 checkpoint](https://huggingface.co/lerobot/pi05_libero_finetuned_v044)

## 五、第二轮模型与公共构建流程

### π0.5 微调和导出

使用通用 VLM 启动模块加载 π0.5 LIBERO 配置。首轮配置冻结视觉语言骨干，训练动作专家和动作投影。共用 LeRobot reader 从策略配置读取动作窗口长度，再由原生 π0.5 processor 对状态、动作和任务指令做预处理。[π0.5 LIBERO 配置](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/pi05/recipes/libero_spatial.yaml)

```bash
torchrun --standalone --nproc-per-node=1 --module scripts.train_vl \
  hyper_parallel/models/pi05/recipes/libero_spatial.yaml \
  --model.loader.factory.config.checkpoint=/path/to/pi05_libero_base \
  --model.loader.weights.checkpoint=/path/to/pi05_libero_base \
  --dataset.frame_offsets.checkpoint=/path/to/pi05_libero_base \
  --dataset.dataset_root=/path/to/LIBERO_LeRobot_v3/libero_spatial \
  --model.loader.factory.config.config_overrides.text_tokenizer_name=/path/to/paligemma-tokenizer \
  --dataset.model_assets.stats_file=/path/to/libero-spatial-pi05-stats.json
```

基础权重采用 LeRobot π0.5 的分位数归一化默认值。统计 JSON 需要包含训练数据的 `observation.state` 和 `action` 的 `q01`、`q99`。原生训练 loss 对整个动作窗口取均值，包含为补齐 episode 尾部而重复的动作。

双卡 FSDP 使用同一份配置。将 `--nproc-per-node` 改为 `2`，并追加 `--fsdp_config.dp_shard_size=2 --training.global_batch_size=2`。冻结的骨干在各卡保留副本，动作专家和投影在根模块分片。联合注意力两侧使用 FP32，梯度以 FP32 归约。

训练时设置 `--checkpoint.save_ckpt=true --checkpoint.save_steps=1` 可保存 HyperParallel checkpoint。导出使用与训练一致的基础策略配置和归一化统计。

```bash
python -m scripts.export_policy pi05 \
  --training-checkpoint /path/to/checkpoints/global_step_1 \
  --base-checkpoint /path/to/pi05_libero_base \
  --tokenizer-dir /path/to/paligemma-tokenizer \
  --stats-file /path/to/libero-spatial-pi05-stats.json \
  --output-dir /path/to/exported-policy
```

导出目录包含 LeRobot 策略、processor 及 tokenizer。将共用评测入口的 `--policy-dir` 指向该目录即可重载。

### 双卡断点恢复对照

使用 LeRobot 提交 `b07adcc5e3ce42c26a248236dbb3571f84c28c43`，在两张 Ascend 910 上比较连续训练 4 步与从第 2 步恢复到第 4 步。两组使用 seed 42、全局 batch size 2、每卡 micro-batch size 1。两卡动作头分片在第 3、4 步均有更新，恢复组和连续组每步的分片 SHA-256 完全一致。

| 步数 | Rank 0 样本 | Rank 1 样本 | 学习率 | Action loss | 梯度范数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 | 4 | 5 | `2.5e-5` | `1.188276824951172` | `6.911948204040527` |
| 4 | 6 | 7 | `2.5e-5` | `0.57130126953125` | `2.385023593902588` |

此前的双卡单步 checkpoint 已导出为可离线加载的 LeRobot 策略。在共用 LIBERO 入口上，导出策略在 NPU 上以 seed 42 执行 `libero_spatial` 任务 0，第 154 步成功，覆盖一回合。

在已配置的 Ascend 环境中，从仓库根目录执行。验证脚本调用原有 VLMTrainer，在每个优化器步记录真实样本索引、学习率、loss、梯度范数和该 rank 动作头分片的 SHA-256。

```bash
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
assets=/path/to/assets
out=/path/to/pi05-resume-validation
common=(
  hyper_parallel/models/pi05/recipes/libero_spatial.yaml
  --model.loader.factory.config.checkpoint="$assets/hf_weights/pi05_libero_base"
  --model.loader.weights.checkpoint="$assets/hf_weights/pi05_libero_base"
  --dataset.frame_offsets.checkpoint="$assets/hf_weights/pi05_libero_base"
  --dataset.dataset_root="$assets/data/LIBERO_LeRobot_v3/libero_spatial"
  --model.loader.factory.config.config_overrides.text_tokenizer_name="$assets/hf_weights/pi05-paligemma-tokenizer"
  --dataset.model_assets.stats_file="$assets/data/LIBERO_LeRobot_v3/libero_spatial/meta/pi05_stats.json"
  --fsdp_config.dp_shard_size=2
  --training.global_batch_size=2
  --training.train_iters=4
)
torchrun --standalone --nproc-per-node=2 scripts/verify_pi05_resume.py "${common[@]}" \
  --checkpoint.checkpoint_dir="$out/continuous" \
  --checkpoint.save_ckpt=true --checkpoint.save_steps=2
torchrun --standalone --nproc-per-node=2 scripts/verify_pi05_resume.py "${common[@]}" \
  --checkpoint.checkpoint_dir="$out/resumed" --checkpoint.save_ckpt=false \
  --checkpoint.restore_from="$out/continuous/global_step_2"
python scripts/verify_pi05_resume.py compare "$out/continuous" "$out/resumed"
```

### FastWAM 接口对照

对照上游提交 `7faa71108368fbb3b6885649f112af607427a2d4` 的 LIBERO 双相机配置。原生训练以 33 个源帧为窗口，采样第 0、4 至 32 帧作为 9 帧视频，读取 32 步动作和 33 步状态。共用 reader 可用每字段帧偏移表达采样，并返回对应的 padding mask。两路相机 resize 后横向拼成 `224 × 448`，归一化、夹爪约定和动作表示由上游配置及 processor 决定。[FastWAM LeRobot v3 配置](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/configs/data/libero_2cam_lerobot_v30.yaml)

将同一份本地 LIBERO Spatial v3 数据分别交给共用 reader 和 FastWAM 原生 v3 reader。在第 0 个 episode 的首帧、中段和末帧，任务文本、动作、状态、两路视频以及各窗口的 padding mask 完全一致。末帧有 31 个动作、32 个状态和每路 8 个视频帧标记为 padding。

训练可沿用 DiTTrainer 的组批、优化器和 checkpoint 编排。首版适配可以在 FSDP 根 forward 内调用上游 `training_loss`，保留 native 的视频和动作 padding、逐样本平均和 scheduler 权重。上游 `build_inputs` 同时包含 VAE、文本编码和可训练的 proprio 投影。若拆出条件阶段，需要把投影保留在可求导的主前向里。[FastWAM 原生训练目标](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/src/fastwam/models/wan22/fastwam.py)

用单层原生 MoT、随机初始化的两路专家、替代 VAE 和合成文本 embedding 在 CPU 上通过了 DiTTrainer 的前反向验证。用带 padding 的真实读入样本验证了两路 loss 为有限正数，proprio 投影获得非零梯度。正式 NPU 验证仍需适配上游 VAE 编码中固定的 `cudagraphs` backend。[FastWAM VAE 调用](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/src/fastwam/models/wan22/fastwam.py#L248)

评测可复用 LIBERO 的任务、初始化、rollout 和指标。策略适配层负责按上游约定预处理两路图像和 proprio、调用 `infer_action`、反归一化与转换夹爪值，并缓存每次重规划输出的动作。上游配置每 10 步重规划，初始化后执行 30 步 warmup，Spatial 单回合上限为 400 步。共用 runner 已支持设置后两项。与上游做动作对齐时还要核对初始状态索引与推理随机种子。[FastWAM LIBERO 配置](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/configs/sim_libero.yaml) · [FastWAM LIBERO 评测实现](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/experiments/libero/eval_libero_single.py)

从真实 LIBERO 环境取了 3 帧观测。共用 canonical observation 与上游评测的两路图像逐像素一致，8 维状态的最大绝对差为 `7.45e-9`。共用 reader 及评测入口可以直接复用，横向拼图归属等首个 FastWAM processor 对齐后再决定。首个模型级对照需要 Wan2.2-TI2V-5B 组件、FastWAM LIBERO 发布权重及配套归一化统计。[FastWAM 资产说明](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/README.md)

### FastWAM eager VAE 训练入口

训练配置使用共用 LeRobot reader 和上游 processor，相机拼图通过公共 CameraCanvas 组件配置。冻结的 Wan VAE 直接调用原生 `encode`，视频和动作专家与 proprio 投影仍在 DiT 主前向中计算梯度。昇腾上将 RoPE 表的拼接放在 FP64 实部、虚部分量上，拼接后恢复上游使用的复数布局。频率表与上游 CPU 路径逐位一致。

用共享 reader 读取同一 episode 的首帧、中间帧和末帧。经过完整 processor 后，视频、动作、状态、提示词和 padding mask 与 FastWAM 原生 reader 一致。用真实 `9 × 224 × 448` 视频、缩小版原生 Wan VAE 和单层 MoT，在昇腾上完成 BF16 前反向和一次参数更新。该验证使用合成文本 embedding。

另用官方 Wan2.2 VAE 权重在昇腾上编码同样尺寸的真实视频，得到 BF16 latent `[1, 48, 3, 14, 28]`。两次完整视频编码逐位一致，视频的首帧 latent 与单图编码也逐位一致。

下面的配置从发布的 LIBERO 策略继续微调。策略文件提供视频和动作专家的权重，本地 Wan 目录提供 VAE、文本编码器和 tokenizer。[训练配置](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/fastwam/recipes/libero_spatial.yaml) · [发布权重](https://huggingface.co/yuanty/fastwam)

```bash
torchrun --standalone --nproc-per-node=1 scripts/train_dit.py \
  hyper_parallel/models/fastwam/recipes/libero_spatial.yaml \
  --model.loader.weights.checkpoint=/path/to/fastwam/libero_uncond_2cam224.pt \
  --model.loader.factory.overrides.model_id=/path/to/Wan2.2-TI2V-5B \
  --model.loader.factory.overrides.tokenizer_model_id=/path/to/Wan2.2-TI2V-5B \
  --model.loader.factory.config_files.model=/path/to/FastWAM/configs/model/fastwam.yaml \
  --model.loader.factory.config_files.data=/path/to/FastWAM/configs/data/libero_2cam_lerobot_v30.yaml \
  --dataset.data_transform.data_config=/path/to/FastWAM/configs/data/libero_2cam_lerobot_v30.yaml \
  --dataset.dataset_root=/path/to/lerobot_v30/libero_spatial_no_noops_lerobot \
  --dataset.data_transform.stats_file=/path/to/fastwam/libero_uncond_2cam224_dataset_stats.json
```

2026-11-30 的组件收敛通过 30 项 CPU 单测。使用本地 LIBERO 数据的同一 episode 首帧和末帧，对照修改前的数据流程，FastWAM 和 π0.5 的 processor 输出均逐位一致。FastWAM 另验证了有效动作数为 32、14、1 的窗口，OpenWAM 验证了同样三种窗口的采样、相机画布和投影输出，均与修改前逐位一致。该轮验证覆盖数据处理和公共组件，训练与闭环评测等待后续复跑。

FastWAM 的策略目录包含训练后的专家和 proprio 投影、模型与数据配置、归一化统计。评测时提供本地 Wan 目录，加载冻结的 VAE、文本编码器和 tokenizer。默认在每回合开始时执行 30 步预热，每 10 步重新预测一段动作。

```bash
python -m scripts.export_policy fastwam \
  --training-checkpoint /path/to/fastwam-dcp/global_step_1 \
  --base-checkpoint /path/to/fastwam/libero_uncond_2cam224.pt \
  --model-config /path/to/FastWAM/configs/model/fastwam.yaml \
  --data-config /path/to/FastWAM/configs/data/libero_2cam_lerobot_v30.yaml \
  --stats-file /path/to/fastwam/libero_uncond_2cam224_dataset_stats.json \
  --step 1 --output-dir /path/to/fastwam-policy

python -m scripts.eval_libero --model fastwam \
  --policy-dir /path/to/fastwam-policy --wan-dir /path/to/Wan2.2-TI2V-5B \
  --device npu:0 --suite libero_spatial --task-ids 0 --episodes 1 \
  --output /path/to/fastwam-libero.json
```

### 模型构建职责收敛

`components/checkpoint/lerobot.py` 和 `components/checkpoint/native.py` 已删除。四个模型的训练配置共用同一个 `materialize_model` 入口，依次执行工厂构建、可选权重恢复、可选训练准备和 forward 适配。权重恢复由 `models.embodied` 的构建流程调用，接收已经构建的模型并执行严格恢复、组件映射或键转换。FastWAM 在 `PolicyTrainingModel` 的 state dict 钩子里保存主路径、恢复共享子模块的别名。DCP 和导出继续使用已有的主键及格式。

GR00T 原始 NVIDIA 分片权重由上游内部模型构造函数读取，配置保留这一原生行为。导出的 GR00T 策略由 LeRobot 的 `GrootPolicy.from_pretrained` 严格重载。π0.5 的键转换、FastWAM 的组件权重和 OpenWAM 的原生严格加载都在模型构建的权重阶段完成。

OpenWAM 的原生初始化方法由配方声明，公共构建器只编排配置组件。数据元信息读取和图像轴标签修正位于数据层。GR00T 与 π0.5 导出及 GR00T 基线脚本复用训练配方构建模型。π0.5 导出跳过初始权重阶段，并用完整 DCP 状态覆盖空初始化模型。评测配置同步使用公共构建与恢复入口。

本轮模型构建收敛通过 96 项相关 CPU 单测，覆盖公共构建阶段顺序、权重失败后的中止与 RNG 恢复、共享参数权重重载、原生目标和条件组件、四份训练配方、导出及评测公共入口。四份真实训练和评测 YAML 已使用当前可选依赖完成解析，实际 LIBERO metadata 的图像特征经原生解析得到 CHW 形状。本轮保持训练进程停止，完整权重下的多卡训练与 LIBERO 闭环结果沿用后续复跑验收。

OpenWAM 使用上游缩小 CPU 架构对照旧加载器与公共构建流程，参数命名、配置、可训练参数、原生 loss 与 metrics 均逐位一致。

## 六、具身训练 RSI 研究计划

本章记录首批实验的执行细节。研究范围与阶段由[总体计划](MASTER_PLAN.md)和[路线图](ROADMAP.md)统一管理。

后端选型和跨框架对照见[B-02 数据处理专题](DATA_PIPELINE.md)。下述 E01 保留为统一读取路径上的诊断实验。

**E01 的诊断问题。** 在真实训练的采样顺序下，OpenWAM-α 是否反复读取相同的视频帧？如果消除这部分重复工作，完整训练步能节省多少时间？在另一套模型上，Agent 能否复用这次经验，更快判断同类优化是否值得做？

这里把一次优化分成两层。内层通过实验找到当前模型更快的等价实现。外层把成功条件、失败原因和验证方法写成下一次能执行的检查，再用未参与开发的任务验证它是否减少了试错。这是本项目对递归自我改进（RSI）的操作性定义。

### 1. 从已有代码出发

以分支提交 `8dc93d2` 为起点。下表区分原方案记录的验证范围与计划新增的实验。早期闭环结果对应当时的实现，公共构建器收敛后仍需复跑。单次 rollout 只能说明链路可以执行，不能代表任务成功率。

| 模型 | 现有依据 | 下一项研究工作 |
|---|---|---|
| [OpenWAM-α](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/openwam_alpha/recipes/libero.yaml) | 双相机轨迹窗口、视频与动作联合损失，已有缩小架构数值对照 | E01 测量窗口重叠和训练等待，建立 WAM 基线 |
| [GR00T N1.7](groot-n17-recipe.md) | LeRobot 单卡对齐、双卡累积与断点恢复、导出重载记录 | 先验证有效训练基线，再研究训练加速。E02 只验证判题器 |
| [FastWAM](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/fastwam/recipes/libero_spatial.yaml) | 已核对首、中、末帧 processor 输出及部分 VAE 路径 | E03 保留为跨 WAM 验证任务，冻结经验后再调优 |
| [π0.5](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/pi05/recipes/libero_spatial.yaml) | 动作专家训练配方、动作计数与[恢复检查](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/scripts/verify_pi05_resume.py) | E04 在 VLA 上检验哪些经验可迁移、哪些应当主动跳过 |

继续复用 VLM／DiT Trainer、各模型的原生目标和现有策略评测入口。任务只约定输入、运行命令和验收证据。参考 [HyperInfraRSI](https://arxiv.org/abs/2612.05885) 的等工作量复测及 [ResearchBoost-Agent](https://github.com/DAGroup-PKU/ResearchBoost-Agent) 的独立判题设计。当前分支没有上游的 `mfu-riser`，首轮无需移植整套控制器。

### 2. E01 先测窗口，再改实现

[TrajectoryWindow](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/data/embodied/trajectory.py) 以某个时间点为锚点，取连续 32 步动作和每路相机的 9 帧画面。[数据读取器](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/data/embodied/dataset.py) 将帧偏移按数据集帧率换成时间偏移。窗口重叠不一定意味着实际重复解码。

以同一轨迹、同一相机、远离边界的两个窗口为例。

| 锚点 | 请求的源帧 | 与第一行相同的帧 |
|---|---|---|
| 0 | 0、4、8、12、16、20、24、28、32 | — |
| 1 | 1、5、9、13、17、21、25、29、33 | 0 帧 |
| 4 | 4、8、12、16、20、24、28、32、36 | 8 帧 |

因此，先统计实际 batch 和 worker 的访问序列。当前配方的 micro batch 为 1，仅做单个样本内去重很可能无效。不能为制造命中率重新排列样本。

1. **测量基线。** 保留原 YAML 作冒烟测试。性能实验另存配置，固定权重、训练数据版本、采样顺序、随机数、全局 batch、精度和设备。建议预热 5 步、计时 20 个完整优化器更新，做三组配对重复。若预热未稳定，先调整窗口并重新冻结协议。
2. **定位瓶颈。** 按数据版本、episode、相机和实际源帧标识统计请求。分开记录同一 worker 内固定缓存容量下的潜在命中、跨 worker 重复、实际解码量和补齐帧。采集取数等待、处理耗时、各 rank 步时及主机峰值内存。拿不到解码计数时标为未知。
3. **提出候选。** 若相同源帧在同一 worker 高频复用且取数阻塞训练，先试有界的解码帧缓存，随机增强仍逐样本执行。若重复低但等待高，改测异步预取。若等待已被计算覆盖，保留负结果，转查模型侧。跨进程共享须计入传输和同步成本。
4. **独立判题。** 对照轨迹首尾、跨 episode、缺失相机槽和短窗口，核对像素、状态、动作、padding、时间索引及样本顺序。重放相同噪声和扩散时间步，核对视频与动作分项损失、梯度和参数更新。预先用基线重复运行标定数值容差。故意错移一帧、翻转 mask、跳过一次更新，验证判题器能拒绝三类错误。
5. **判定收益。** 单独采集 profiling，正式计时关闭探针。从取下一批数据到完成优化器更新，含梯度累积与设备同步，按最慢 rank 计时。主指标为全局有效样本数除以墙钟时间，重复分片仅计一次。交替运行基线和候选，报告每组原始值、加速比中位数及范围。收益未超过基线波动或正确性失败时不采纳。

首轮只验证训练执行的等价性。涉及改变采样分布、预测长度或训练目标的算法另立题目，按相同训练预算比较学习曲线和多任务、多种子的 LIBERO 成功率。

### 3. 如何检验 RSI 是否有效

先在 E01 和 GR00T 训练优化中形成经验，再冻结规则、工具和检索方式。E02 仅作独立判题器回归，负例与留出答案不进入解题经验库。详见[基线与验收协议](ACCEPTANCE.md)。每条经验写清适用前提、可观察信号、推荐操作、反例、验证命令和原始证据。例子是“只有发现可复用的帧且输入等待暴露在关键路径上，才优先评估缓存”。这条规则仍待验证。

在 E03、E04 分别比较三组。A 使用通用 Agent 和固定判题器，B 增加静态具身知识，C 在 B 上增加从开发任务提炼的经验。各组使用相同 Agent 版本、独立干净工作区、相同基线和卡时预算。禁止读取其他组的候选代码和实验记录。预先确定目标和停止条件，不因某组失败而改题。

- **训练是否更快**：通过验收的最佳样本吞吐、峰值内存和复测波动。
- **解题是否更快**：达到同一目标所需卡时、试验次数、无效试验占比和 Agent Token 消耗。未达标也计入，单列预算耗尽次数。
- **经验是否可迁移**：重点比较 C 与 B。记录误用经验造成的退化。两个留出模型只能提供初步案例，泛化结论需要扩大独立任务集并重复验证。

### 4. 多端协作与成果记录

每道题使用一个 GitHub Issue 保存目标、冻结条件和进展。每个候选使用独立分支或 worktree，PR 关联题号。多台机器只共享版本化代码和脱敏记录，各自保留权重、原始日志和数据。首次执行先在仓库内确认 `gh repo view` 指向目标 fork，避免回写上游。

| 角色 | 读取 | 写回 |
|---|---|---|
| 出题与研究 | 本方案、[技术报告](vla-wam-technical-report.md)、原始配方 | Issue 中的假设、基线 SHA、数据版本、预算和验收规则 |
| 实现与实验 | Issue、对应代码快照、可用设备 | 候选 PR、运行编号、配置差异、原始计时和异常原因 |
| 独立复核 | 冻结判题器、候选 SHA、基线 | 复测结论、失败样例、是否可采纳 |
| 报告与论文 | 通过复核的实验及负结果 | 技术报告记录方法与限制，论文逐项关联主张、对照组和证据 |

以下命令供各端 CLI 使用。领取任务前查看最新评论，声明负责范围和运行编号。发布前检查本次摘要，避免上传私有路径、凭证和内部集群信息。

```bash
REPO=Cui-yshoho/hyper-parallel
gh issue list -R "$REPO" --state open --search 'E01 in:title'
# 设置 ISSUE 为实际题号。各端从同一条 Issue 恢复上下文。
gh issue view "$ISSUE" -R "$REPO" --comments
git rev-parse HEAD
# 实验结束后，由获授权的执行端发布已审核的摘要。
gh issue comment "$ISSUE" -R "$REPO" --body-file "$SUMMARY"
```

建议每次交接使用下面的最小记录。任务状态采用待测、运行中、待复核、已采纳、未采纳或阻塞。原始数据保留在获准的存储位置，证据索引用可追溯的脱敏标识。

```text
题号 / 运行编号 / 状态 / 执行角色
基线 SHA / 候选 SHA / 配方与数据标识 / 硬件与软件版本
本次假设 / 唯一改动 / 复现命令 / 预算
正确性检查 / 各次吞吐与步时 / 峰值内存 / 证据索引
结论与适用范围 / 未解决问题 / 下一端应执行的动作
```

E01 的访问分布与等待时间进入性能报告。论文主线是跨任务调优成本，按[对照设计](RESEARCH_QUESTIONS.md)评估。当前尚无本轮 RSI 的性能实测。
