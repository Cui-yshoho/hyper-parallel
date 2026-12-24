# 具身训练基准

默认比较 **WorldTrainer 和外部训练实现**。先用同一批数据检查每次参数更新，再测在线训练吞吐和峰值显存。需要了解原生框架整体开销时，单独运行上游训练入口。

| 模型 | 默认精度与性能对照 | 原生训练入口（仅性能） |
| --- | --- | --- |
| [GR00T N1.7](configs/reference/groot.yaml) | LeRobot 的 [update_policy](https://github.com/huggingface/lerobot/blob/b07adcc5e3ce42c26a248236dbb3571f84c28c43/src/lerobot/scripts/lerobot_train.py#L181-L323) | LeRobot GR00T |
| [π0.5](configs/reference/pi05.yaml) | LeRobot 的 update_policy，直接调用 π0.5 policy | LeRobot π0.5 |
| [OpenWAM-α](configs/reference/openwam_alpha.yaml) | [OpenWAMTrainer](https://github.com/OpenWAM-Official/OpenWAM/blob/74457862cd39f4f0147e99eced627931a5617ed1/openwam/train/openwam_trainer.py) 的优化器和联合损失，Accelerate 执行更新 | OpenWAM scripts/train.py |
| [Fast-WAM](configs/reference/fastwam.yaml) | [Wan22Trainer](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/src/fastwam/trainer.py) 的训练模块选择，原生 training_loss 和 Accelerate 更新 | FastWAM scripts/train.py |

默认两端各自加载相同的模型配方、数据窗口和预处理，外部参考独立执行训练更新。这样可以检查 WorldTrainer 的反向、裁剪和参数更新，但无法发现两端共用的数据处理或模型实现中的错误。两套 VLA 参考来自开源框架 LeRobot，不代表 NVIDIA 或 OpenPI 原生训练。

## 运行更新对照

在 `embodied/` 目录按 [QUICKSTART.md](../../QUICKSTART.md) 安装项目和对应模型依赖，准备本地资产并设置 `ASSET_ROOT`。默认使用单张 NPU，同一环境需能导入 Accelerate 与对应的上游训练模块。各模型可分环境执行。输出目录须为新目录。

```bash
# CPU 自检，只需要训练包和 PyTorch
python -m benchmarks.training.suite --models smoke --output outputs/check

# 四套模型依次执行，单个模型失败仍继续下一项
python -m benchmarks.training.suite --output outputs/libero

# 也可以在各自的依赖环境里单独运行
python -m benchmarks.training.suite --models groot pi05 --output outputs/vla
python -m benchmarks.training.suite --models openwam_alpha --output outputs/openwam
python -m benchmarks.training.suite --models fastwam --output outputs/fastwam
```

默认先做 2 步精度对照。通过后，每个实现预热 10 步、测量 50 步，独立重复 3 轮。某个模型精度不一致或缺少证据时，跳过该模型计时，最终返回非零退出码。`--phase accuracy --steps 5` 可单独延长精度检查。`--phase performance` 仅测性能，精度栏标为 `not_run`。`--timeout` 是每次子进程启动后的最长秒数，默认 3600。

## 配置口径

默认单卡、全局 batch 1、累积 1、种子 42。固定学习率，保留模型各自的监督定义。Fast-WAM 的更新对照将两端 AdamW 的 betas 都设为上游的 (0.9, 0.95)，常规训练配方不变。

| 计划 | 训练实现与上游参考 | 保留的差异 |
| --- | --- | --- |
| [GR00T N1.7](configs/reference/groot.yaml) | [LeRobot GR00T](https://github.com/huggingface/lerobot/blob/b07adcc5e3ce42c26a248236dbb3571f84c28c43/src/lerobot/policies/groot/configuration_groot.py) 的优化器预设与参数分组，按有效动作坐标归约 | 使用 LIBERO Spatial 和本地处理器。原生 LeRobot 另用单卡计划 |
| [π0.5](configs/reference/pi05.yaml) | [LeRobot π0.5](https://github.com/huggingface/lerobot/blob/b07adcc5e3ce42c26a248236dbb3571f84c28c43/src/lerobot/policies/pi05/configuration_pi05.py) 的 50 步动作配置和 2.5e-5 学习率，训练专家和投影层 | 使用固定学习率，训练计数含末尾重复动作。[OpenPI 的 pi05_libero](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/training/config.py) 为 10 步、batch 256、峰值学习率 5e-5，不能混用 |
| [OpenWAM-α](configs/reference/openwam_alpha.yaml) | [OpenWAM 训练配置](https://github.com/OpenWAM-Official/OpenWAM/blob/74457862cd39f4f0147e99eced627931a5617ed1/configs/train.yaml) 的 BF16、AdamW、1e-4 和权重衰减 0.01 | 使用转换后的 OpenWAM-LIBERO 原生动作数据。每卡微批从上游默认 16 调到 1，固定学习率，冻结编码器按微批搬运 |
| [Fast-WAM](configs/reference/fastwam.yaml) | [FastWAM LIBERO 双相机配方](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/configs/task/libero_uncond_2cam224_1e-4.yaml) 的 1e-4 和权重衰减 0.01 | 每卡微批从 16 调到 1，使用 NVIDIA LIBERO Spatial v3、固定学习率、BF16 参数和 AdamW 状态。数据源与上游 no-noops 轨迹不同 |

## 如何检查差异

- 查看 `results.csv`。每个模型、训练实现占一行。末步 loss、裁剪前全局梯度范数来自精度进程。误差列是跨 rank 和更新步的最大绝对差，两端共用。性能列为各轮全局样本吞吐的中位数、最小值、最大值，以及所有轮次的最大显存字节数。缺失结果留空。CPU 自检的显存零值表示无加速卡。
- 查看 `<模型>/accuracy/accuracy.json`。出现差异时按 rank、步号和字段定位。两端独立读取原始样本，逐字段比较原始数据、处理后输入和掩码的摘要、前向前随机状态、窗口与有效计数。相同随机状态不保证底层算子产生相同噪声。当前没有注入外部噪声或时间步。
- 逐步比较总损失、模型返回的分项指标和裁剪前梯度范数。按参数名在每个本地分片抽取最多 16 个位置，对照初值、裁剪后梯度、参数增量和 Adam 两阶矩。抽检已注册冻结参数是否变化。外置编码器不在参数抽检范围。无有效更新证据不能通过。`sampled_match` 仅表示抽检一致，不能证明全量权重一致、收敛或 LIBERO 成功率达标。
- 默认零容差。仅当验证协议已指定容差时，向 suite 或精度入口传入 `--atol`、`--rtol`。浮点误差上限为 `atol + rtol × abs(外部参考值)`。掩码、输入摘要、窗口、计数、初始权重抽样及配置保持严格比较。不同分片布局不作逐片比较。
- 原始记录位于 `accuracy/{reference,candidate}/trace-<rank>.jsonl`。性能结果在 `performance/comparison.json`，各轮配置、命令和日志在 `performance/<实现>/<轮次>/`。单卡 WorldTrainer 的原始目录名为 `torch`。抽检记录含少量参数和梯度值，应按训练资产权限保存。

```bash
python -m benchmarks.training.accuracy benchmarks/training/configs/reference/groot.yaml --output outputs/groot-accuracy
python -m benchmarks.training.runner benchmarks/training/configs/reference/groot.yaml --output outputs/groot-perf
```

## 单独测原生训练流程

```bash
python -m benchmarks.training.suite --track native --models groot \
  --reference-python /path/to/lerobot-env/bin/python --output outputs/groot-native

export OPENWAM_ROOT=/path/to/OpenWAM
python -m benchmarks.training.suite --track native --models openwam_alpha --output outputs/openwam-native

export FASTWAM_ROOT=/path/to/FastWAM
python -m benchmarks.training.suite --track native --models fastwam --device cuda --output outputs/fastwam-native
```

- 外部环境需安装 PyYAML、对应训练依赖和本地缓存。LeRobot 使用 b07adcc5。π0.5 另需将 `LEROBOT_PI05_PATH` 指向同一初始权重转换的 LeRobot 目录，包含模型、配置和前后处理器，并保证分词器可离线访问。使用 `--models pi05` 运行。
- WAM 需要上游 Git 工作区、Accelerate 和 DeepSpeed。FastWAM 的原生设备选择依赖 CUDA，指定 NPU 时标为不支持。可用 `--device cuda` 同时切换两端。上游脚本可能在结束时保存大文件，需预留磁盘空间。
- 计时从预热后首次取批开始，到最后一次更新完成。原生采样、预处理、精度、优化器调度和日志可能不同。独立记录两端吞吐与原生 loss，精度列为 `not_run`，不计算加速比。请核对各轮 `native_argv.json`、日志和模型资产。
- 需要排查分布式后端时可显式使用 `--track backends`，沿用双卡 Torch 与 Hyper FSDP2 计划。
