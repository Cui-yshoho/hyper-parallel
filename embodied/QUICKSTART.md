# WorldTrainer 入门

在本目录内执行以下命令。每个作业使用新的输出目录，避免误覆盖实验。单进程直接训练，多进程默认使用根模块 FSDP2。Torch 后端还支持 DDP，无需安装 HyperParallel 或 RSI 服务。

## 1. 先试一次更新和续训

使用 Python 3.10 以上版本和 PyTorch 2.10。已有昇腾环境时先激活匹配的 Python、torch_npu 和 CANN。安装训练包后可从任意目录调用命令。

```bash
python -m pip install -e .
embodied-train smoke --output-dir outputs/first
embodied-train smoke --resume outputs/first/step-2 --output-dir outputs/restart
python -m embodied.evaluation.reload smoke outputs/restart/export
```

`smoke` 是独立的合成动作回归任务。默认在 CPU 上跑 4 步，每两步保存一次。第二条训练命令从第 2 步恢复，再执行两步。检查两份 `metrics.jsonl` 的第 3、4 步，样本索引、损失、梯度范数应相同。真实配方缺少资产时会直接报错。

## 2. 准备模型和数据

首批配方用于 LIBERO 微调。推荐在模型各自的训练环境里安装本包。底层依赖参考 [LeRobot b07adcc5](https://github.com/huggingface/lerobot/tree/b07adcc5e3ce42c26a248236dbb3571f84c28c43) 的数据集组件、GR00T 所用的 OpenCV、Transformers 5.22.2、Diffusers 0.37.0 及 [OpenWAM 74457862](https://github.com/OpenWAM-Official/OpenWAM/tree/74457862cd39f4f0147e99eced627931a5617ed1)。[OpenWAM-α](src/embodied/models/openwam_alpha/README.md) 复用下述 Fast-WAM 的基础组件，另需 Pillow。该配方的训练、续训和导出无需安装 OpenWAM，官方参考端和策略服务仍使用上游环境。使用 Hyper 后端时另行安装当前 HyperParallel 仓库。不要在训练过程中切换依赖。

[π0.5](src/embodied/models/pi05/README.md) 使用 LeRobot Dataset、Transformers 5.22.2 和 PaliGemma 分词器。π0.5 与 GR00T 的训练、导出和动作预测均无需 LeRobot Policy。[Fast-WAM](src/embodied/models/fastwam/README.md) 使用 LeRobot Dataset、PyAV、torchvision、einops、OmegaConf、Transformers 5.22.2 和 Diffusers 0.37.0。训练、续训和导出均无需安装 FastWAM 或下载其源码。按需准备相应模型的依赖和资产。

[Cosmos3-Edge Reasoner](src/embodied/models/cosmos3_reasoner_edge/README.md) 使用独立的 VideoPhy-2 视频问答配方。准备完整 Edge 快照和视频对话后，执行 `embodied-train cosmos3_reasoner_edge --check` 检查资产。

[Cosmos3-Nano Reasoner](src/embodied/models/cosmos3_reasoner_nano/README.md) 使用完整 Nano 视觉语言权重和相同的对话格式。可从本地基座 DCP 恢复权重。两个 Reasoner 配方均使用 Transformers 4.57.1 进行文本回答 SFT，训练与数据准备无需安装 Cosmos Framework。

[Cosmos3-Edge Generator](src/embodied/models/cosmos3_generator_edge/README.md) 按视频和文本描述训练视频生成分支。使用单独的 Diffusers 环境，可导出并重载生成流水线。三个视频任务均不需要机器人数据。Edge Reasoner 的三方实测见[训练对照](benchmarks/training/REASONER.md)。

[Cosmos3-Edge](src/embodied/models/cosmos3_edge/README.md) 使用仓内单系统架构、Diffusers `6ad35739` 的 NVIDIA Transformer 和 VAE，以及本地分词器，在 OpenWAM-LIBERO 上联合训练视频与动作。

[Cosmos3-Nano](src/embodied/models/cosmos3_nano/README.md) 使用 `torchrun --standalone --nproc-per-node=8 -m embodied.train cosmos3_nano` 进行 DROID 联合训练。准备 DCP 基座、分词器、Wan2.2 VAE 和三相机数据。只有复跑 NVIDIA 参考端时才需要 Cosmos Framework。

将 `ASSET_ROOT` 指向已有资产的公共父目录。可按 [GR00T 配方说明](src/embodied/models/groot_n17/README.md) 和 [OpenWAM 配方说明](src/embodied/models/openwam_alpha/README.md) 准备以下目录。

```text
$ASSET_ROOT/
├── hf_weights/
│   ├── GR00T-N1.7-3B/
│   ├── Cosmos-Reason2-2B-processor/
│   ├── Cosmos3-Edge/
│   ├── pi05_libero_base/
│   ├── pi05-paligemma-tokenizer/
│   ├── fastwam/
│   │   ├── libero_uncond_2cam224.pt
│   │   └── libero_uncond_2cam224_dataset_stats.json
│   ├── Wan2.2-TI2V-5B/
│   │   ├── Wan2.2_VAE.pth
│   │   ├── models_t5_umt5-xxl-enc-bf16.pth
│   │   └── google/umt5-xxl/
│   └── OpenWAM-Alpha-Pretrain-Foundation-Model/
└── data/
    ├── LIBERO_LeRobot_v3/libero_spatial/
    └── OpenWAM-LIBERO/
```

```bash
export ASSET_ROOT=/path/to/assets
embodied-train groot_n17 --check
embodied-train openwam_alpha --check
embodied-train cosmos3_edge --check
embodied-train pi05 --check
embodied-train fastwam --check
python examples/groot_n17/train.py --output-dir outputs/groot-one
python examples/openwam_alpha/train.py --output-dir outputs/openwam-one
embodied-train cosmos3_edge --steps 1 --export --output-dir outputs/cosmos3-one
```

`--check` 只检查配方和必需文件。用 `--set pretrained=/path/to/model --set data.path=/path/to/data` 覆盖路径，GR00T 还可设置 `--set model_args.processor_path=/path/to/processor`。样例默认单步。多步训练使用下方通用入口。

GR00T 的普通训练默认按种子打乱窗口。复现旧版顺序训练，或从旧版顺序采样断点续训时，传入 `--set training.shuffle=false`，保持断点记录的采样设置。精度诊断和断点对照仍按顺序取样。参见 [GR00T 留出验证](benchmarks/training/README.md#gr00t-留出验证)。

π0.5 还需要 Spatial 目录下的 `meta/pi05_stats.json`。从训练集统计得到动作和状态各维的 q01、q99，按 LeRobot stats 格式保存。Fast-WAM 使用模型配套统计和同一套 NVIDIA Spatial v3 轨迹。两个新配方可分别用 `--set model_args.tokenizer_path=/path/to/tokenizer` 和 `--set model_args.wan_path=/path/to/Wan` 指定额外资产。

## 3. 双卡训练与导出

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
python -m torch.distributed.run --standalone --nproc-per-node=2 -m embodied.train \
  groot_n17 --backend hyper --steps 2 --save-every 1 --export --output-dir outputs/groot
python -m torch.distributed.run --standalone --nproc-per-node=2 -m embodied.train \
  groot_n17 --backend hyper --steps 3 --resume outputs/groot/step-2 --output-dir outputs/groot-resume
python -m embodied.evaluation.reload groot_n17 outputs/groot/export
```

使用 `--backend torch` 选择原生 FSDP2。把模型名换成 `openwam_alpha` 可启动视频与动作联合训练。导出后使用 `python -m embodied.evaluation.reload openwam_alpha outputs/openwam/export` 检查原生模型。GR00T 重载仍需访问原始模型及处理器路径。重载只检查资产和参数，不代表策略质量。

π0.5 与 GR00T 默认保持根模块分片。FSDP2 可加 `--set model_args.shard_blocks=true`，按动作专家或注意力块分片。可单独加 `--set model_args.activation_checkpointing=true` 启用非重入重计算。两项默认为关，续训时须保持配置一致。显存和精度范围见[双卡实测](benchmarks/training/MODELING.md)。

要与 LeRobot 的多卡训练采用相同的梯度同步方式，可在训练和续训命令中都使用 `--backend torch --strategy ddp`。每张卡需要容纳完整模型、梯度和优化器状态。DDP 在累积的最后一个微批同步梯度，再对完整梯度裁剪一次。Hyper 后端仅支持 FSDP2。复现 GR00T 配对实验请使用[专用入口](benchmarks/training/README.md#groot-ddp)，该入口还对齐数据顺序、随机采样和损失权重。

| 参数 | 含义 |
| --- | --- |
| `--steps` | 目标优化器步数，含已恢复步数 |
| `--set training.micro_batch=2` | 每个数据并行副本的样本数 |
| `--set training.accumulation=2` | 每步累积的微批数，全局 batch 等于卡数 × 单卡微批 × 累积次数 |
| `--set training.shuffle=true` | 按 seed 和 epoch 确定顺序，跨 epoch 补足完整窗口 |
| `--save-every N` | 每 N 步保存每个 rank 的模型、AdamW 和随机状态。0 关闭保存 |
| `--export` | 最后一步完成后单独导出推理资产 |

续训时保持后端、并行策略、卡数和训练配置一致。检查点含完整冻结参数，多卡会保存副本，运行前预留足够主机内存及磁盘。双卡 OpenWAM 一次检查点约 58 GiB。所有 rank 必须能访问同一输出目录。只有包含 `manifest.json` 的步骤目录可以恢复。迁移后端时从原始权重重新启动。

### 冻结编码器常驻设备

默认 `resident_encoders: []` 下，Fast-WAM 在 CPU 保留冻结的文本权重，每个微批将权重复制到设备，在线编码后直接释放临时副本，省去回传。VAE 已在线驻留。显存充足时可让文本编码器常驻，再启用两个数据读取进程。OpenWAM-α 可独立选择 `text_encoder`、`vae` 或两者。模型只在初始化时迁入所选编码器，继续在线计算条件特征，保持原有冻结范围。续训使用与保存时相同的驻留设置。

```bash
python -m embodied.train fastwam --set 'resident_encoders=[text_encoder]' --output-dir outputs/fast-resident
python -m embodied.train fastwam --set 'resident_encoders=[text_encoder]' --set loader.num_workers=2 --set loader.prefetch_factor=1 --output-dir outputs/fast-prefetch
python -m embodied.train openwam_alpha --set 'resident_encoders=[text_encoder,vae]' --output-dir outputs/open-resident
```

先固定数据加载设置，对照峰值显存和步时。显存不足时缩减列表或恢复默认值。按[实机对照步骤](benchmarks/training/README.md#resident-bench)比较吞吐和精度。

### 多进程读取、异步预取与 H2D

默认保持同步读取。下面三组使用相同的 GR00T 配方、每卡微批和累积次数。先比较前两组，确认读取等待下降后再看第三组的传输收益。多卡时将相同的 `--set` 参数追加到上面的分布式命令。

```bash
# 无需模型权重。设备用例需要可用的 CUDA 或 NPU，覆盖 worker 张量传输和异步复制
python -m unittest discover -s tests/ut -p test_data_pipeline.py -v

base=(groot_n17 --device npu --steps 60 --set training.accumulation=2)
workers=(--set loader.num_workers=2 --set loader.prefetch_factor=1)
python -m embodied.train "${base[@]}" --output-dir outputs/groot-sync
python -m embodied.train "${base[@]}" "${workers[@]}" --output-dir outputs/groot-prefetch
python -m embodied.train "${base[@]}" "${workers[@]}" --set loader.async_h2d=true --output-dir outputs/groot-h2d
```

| 配置 | 默认值 | 作用 |
| --- | --- | --- |
| `loader.num_workers` | 0 | 每个训练进程的后台读取进程数。0 在主进程同步读取 |
| `loader.prefetch_factor` | 1 | 每个 worker 预取的微批数。仅多进程生效 |
| `loader.timeout` | 120 | 主进程等待 worker 返回数据的超时秒数。首次加载慢时可调大 |
| `loader.async_h2d` | false | CUDA 或 NPU 使用独立流复制组批后仍在主机的张量，可单独开启 |

- 多进程使用 PyTorch DataLoader 和 spawn。只向 worker 发送可序列化的 Map-style 数据集，优先调用 `__getitems__`，普通数据集按索引读取。LeRobot 继续负责视频解码与多相机并行。8 卡、每卡 2 个 worker 会启动 16 个读取进程，需检查 CPU 线程、共享内存和文件描述符额度。
- 同步和多进程读取都优先使用数据集的批量接口。每个微批按训练种子加全局起始位置初始化 Python、NumPy 和 Torch CPU 随机数。同步读取结束时恢复主进程随机状态，包括读取失败时。数据集自带的生成器和依赖 worker 状态的变换仍需单独验证。
- 断点记录完整的 `loader` 配置。续训可以在正整数之间调整 worker 数量，其他配置须保持一致。切换同步与多进程读取、调整预取深度、超时或异步搬运时，请使用独立实验目录重新训练。缺少读取配置的旧断点只能按默认配置恢复，并会输出警告。
- H2D 使用固定主机内存和事件，先提交首个微批，在当前微批计算前提交下一份。累积次数为 1 时没有同一步内的下一份可重叠。π0.5 和 smoke 将主机组批与搬运分开。GR00T、Fast-WAM、OpenWAM 沿用原配方，已在设备上的输入、编码器权重和配方内部的传输不重复搬运。
- 逐步对比 `window_ids`、`source_windows`、有效监督量、Loss 与梯度范数。剔除前 10 步后，比较 `step_time_ms` 和逐卡 `data_by_rank`。预取开启后 `dataset_read_host_ms` 反映前台取数等待，包含首次启动开销。`async_h2d_bytes` 记录本步复制流实际提交的张量字节数，全局值按卡求和。为 0 时没有额外 CPU 张量需要搬运。实际重叠以设备时间线为准。

Fast-WAM 的默认 AdamW 参数已与上游统一为 `betas=(0.9, 0.95)`。旧版常规训练的断点若使用 `beta2=0.999`，请在恢复命令中显式传入 `--set model_args.adam_beta2=0.999`。恢复前会检查断点中的优化器参数，防止加载状态时覆盖当前配方。

## 4. 看结果与定位失败

- `resolved_config.yaml` 保存生效配置、实际包路径、版本及模型和数据描述文件摘要。运行时使用[原始配方](src/embodied/recipes/)或其副本。
- `metrics.jsonl` 每行对应一次优化器更新。查看 `window_ids`、`loss`、`grad_norm`、监督计数和耗时。取数耗时含模型处理器与在线条件编码。训练日志含同步和抽检开销，正式对照采用[基准测试协议](docs/TRAINING_BENCHMARK.md)。
- `summary.json` 记录状态、完成步数、首步参数抽检和失败阶段。抽检没有观察到变化时，检查梯度、学习率和训练范围。参数抽检不能替代全量精度对照。

安装 hf-libero，准备好 LIBERO 模拟器资产和可用的 MuJoCo 渲染后端后，可以用 GR00T 导出目录试跑任务。先配置好 LIBERO 数据路径，避免在无人值守的进程中弹出初始化输入提示。

```bash
python -m embodied.evaluation.libero --policy-dir outputs/groot/export \
  --task-ids 0 --episodes 1 --output outputs/groot/libero.json
python -m unittest discover -s tests/ut -v
```

### 从导出策略预测一段动作

下面的命令使用真实观测，不需要仿真器。训练时打开导出，再用独立进程重载。按需选取其中一套运行。

```bash
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
embodied-train pi05 --steps 2 --export --output-dir outputs/pi05
python -m embodied.evaluation.reload pi05 outputs/pi05/export
python -m embodied.evaluation.predict pi05 outputs/pi05/export --index 96

embodied-train fastwam --steps 2 --export --output-dir outputs/fastwam
python -m embodied.evaluation.reload fastwam outputs/fastwam/export
python -m embodied.evaluation.predict fastwam outputs/fastwam/export --index 96
```

`--index` 是数据集行号。两种模型都只读取当前观测作为预测条件，返回动作形状、每维有效数和反归一化后的 MAE。预测可用 `--data` 指定 Spatial 目录，Fast-WAM 重载和预测可用 `--wan-path` 指定冻结编码器。只使用可信的导出目录。两套模型环境都已准备好时，运行 `python -m unittest discover -s tests/st -v` 核对真实窗口、相机和训练范围。

## 5. 新增配方

在 `src/embodied/models/` 增加延迟加载的 Recipe，在 `models/registry.py` 登记名称，提供 YAML、参数校验、模型说明和独立样例。Recipe 提供可索引数据集、模型、组批、优化器、导出接口和计数名称。模型返回可反向均值和独立日志分量。组批返回输入和均值分母。每步按全部微批和所有 rank 的分母做一次归约。自定义优化器需验证分片状态格式。增加单步、不同有效数累积、恢复与重载对照。

## 6. 短程验证记录

2026-12-24 在分支基点 `8d6ff252` 加本次训练包改动上验证。使用 Python 3.12、PyTorch 2.10.0、torch_npu 2.10.0.post7 和上文指定的模型版本。使用内置配方、seed 42、单卡微批 1、顺序采样。训练加 `--steps 2 --save-every 1`，续训改用新目录及 `--steps 2 --resume <原目录>/step-1`。表中展示第 2 步结果，梯度范数在裁剪前统计。

| 模型 | 卡数 | 累积次数 | 损失 | 梯度范数 |
| --- | ---: | ---: | ---: | ---: |
| GR00T N1.7 | 1 | 1 | 1.257458 | 1.802426 |
| GR00T N1.7 | 2 | 1 | 1.160672 | 1.290062 |
| GR00T N1.7 | 2 | 2 | 1.158315 | 1.532882 |
| OpenWAM-α | 1 | 1 | 0.888289 | 7.200278 |
| OpenWAM-α | 2 | 1 | 1.044860 | 8.029170 |

双卡两种后端的窗口、损失和梯度范数一致。累积次数为 1 的各组均对照了同后端续训。OpenWAM-α 双卡第 2 步的两个分片逐项比较，每个分片的 2089 个模型状态项、1651 组 AdamW 一阶和二阶矩均相等。两种模型均完成导出和独立进程重载。

本环境中 Torch 原生 FSDP2 在昇腾上打包超大梯度时出现偏差。对至少含 2³¹ 个元素的缓冲区，Torch 适配层按 rank 分段复制，配置中记录 `rankwise_gradient_packing`。OpenWAM-α 双卡首步梯度范数与两个未分片副本的平均梯度参考均为 0.886266。升级 PyTorch 或 torch_npu 后应重新核对该路径。

短程验证只覆盖训练正确性。各行的全局 batch 可能不同。稳态吞吐、收敛和 LIBERO 闭环成功率仍需独立评测。

### 第二批模型验证

2026-12-24 在 `2d05d730` 加第二批配方改动上，使用上文相同的设备环境和采样规则，单卡微批和累积次数均为 1。两套配方共用 NVIDIA LIBERO Spatial v3。Fast-WAM 本次使用该数据源，未使用上游默认的 512 像素 no-noops 轨迹。以下是第 2 步的实测值。

| 模型 | 卡数 | 损失 | 裁剪前梯度范数 | 每步计数 |
| --- | ---: | ---: | ---: | --- |
| π0.5 | 1 | 0.931958 | 5.056328 | 50 动作步 |
| π0.5 | 2 | 0.925319 | 3.135403 | 100 动作步 |
| Fast-WAM | 1 | 0.642383 | 7.499621 | 1 样本 |
| Fast-WAM | 2 | 0.812112 | 6.332080 | 2 样本 |

- 单卡及双卡 Torch、Hyper 均从第 1 步恢复，下一步的窗口、损失、监督计数和梯度范数与连续训练一致。
- 双卡跨后端逐项比较第 2 步两个分片，模型状态和 AdamW 两阶矩相等。π0.5 每个分片包含 813 个模型状态项、208 组优化器状态。Fast-WAM 分别为 1651 项、1651 组，双卡视频和动作损失分别为 0.692467、0.119645。
- π0.5 训练只调用动作专家内部层，冻结未使用的语言输出头以免权重衰减影响它。Fast-WAM 采用 BF16 参数和 AdamW 状态，检查点只保存 MoT 与状态投影及续训状态。没有与旧配方的 FP32 主权重路径做收敛对照。
- 两种模型完成导出、独立进程重载和动作预测。在第 0 条轨迹的第 96 帧分别输出 50 和 32 步七维动作，掩码均保留 14 步。该单窗口检查只验证预测流程，不能用于策略排名。
