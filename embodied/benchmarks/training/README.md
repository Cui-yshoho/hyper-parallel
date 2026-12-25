# 具身训练基准

默认比较 **WorldTrainer 和外部训练实现**。从同一份原始数据分别构造训练样本，先检查输入和参数更新，再独立测量两套训练流程的在线吞吐与峰值显存。

| 模型 | 共用输入排查（--track reference） | 默认原生精度与性能对照 |
| --- | --- | --- |
| [GR00T N1.7](configs/native/groot.yaml) | LeRobot 的 [update_policy](https://github.com/huggingface/lerobot/blob/b07adcc5e3ce42c26a248236dbb3571f84c28c43/src/lerobot/scripts/lerobot_train.py#L181-L323) | LeRobot GR00T |
| [π0.5](configs/native/pi05.yaml) | LeRobot 的 update_policy，直接调用 π0.5 policy | LeRobot π0.5 |
| [OpenWAM-α](configs/native/openwam_alpha.yaml) | [OpenWAMTrainer](https://github.com/OpenWAM-Official/OpenWAM/blob/74457862cd39f4f0147e99eced627931a5617ed1/openwam/train/openwam_trainer.py) 的优化器和联合损失，Accelerate 执行更新 | OpenWAM scripts/train.py |
| [Fast-WAM](configs/native/fastwam.yaml) | [Wan22Trainer](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/src/fastwam/trainer.py) 的训练模块选择，原生 training_loss 和 Accelerate 更新 | FastWAM scripts/train.py |

默认使用 `--track native`。两边在独立进程中从原始数据开始，分别使用上游训练脚本和 WorldTrainer 的数据集、处理器与训练循环。GR00T 和 π0.5 的参考是开源 LeRobot。可选 `--track reference` 共用项目配方和数据处理，仅用于定位更新差异。四套模型尚待实机验证。

## 运行更新对照

在 `embodied/` 目录按 [QUICKSTART.md](../../QUICKSTART.md) 安装项目和对应模型依赖，准备本地资产并设置 `ASSET_ROOT`。默认单卡，FastWAM 使用 CUDA，其余计划使用 NPU，同一环境需能导入 Accelerate 与对应的上游训练模块。各模型可分环境执行。输出目录须为新目录。

```bash
# CPU 自检，只需要训练包和 PyTorch
python -m benchmarks.training.suite --models smoke --output outputs/check

# 昇腾上先用 GR00T 做两步原生精度对照
python -m benchmarks.training.suite --models groot --phase accuracy --device npu --output outputs/groot-check

# 四套模型依次执行，需要满足各自的设备和依赖要求
python -m benchmarks.training.suite --output outputs/libero

# 也可以在各自的依赖环境里单独运行
python -m benchmarks.training.suite --models groot pi05 --output outputs/vla
python -m benchmarks.training.suite --models openwam_alpha --output outputs/openwam
python -m benchmarks.training.suite --models fastwam --output outputs/fastwam
```

默认先做 2 步精度对照。通过后，每个实现预热 10 步、测量 50 步，独立重复 3 轮。某个模型精度不一致或缺少证据时，跳过该模型计时，最终返回非零退出码。`--phase accuracy --steps 5` 可单独延长精度检查。`--phase performance` 仅测性能，精度栏标为 `not_run`。`--timeout` 是每次子进程启动后的最长秒数，默认 3600。

## 配置口径

单卡、全局 batch 1、累积 1、种子 42。精度检查按顺序采样，在前向或扩散加噪前重新设定每步种子。若优化器带有 initial_lr，在更新时使用该基础学习率并随后恢复调度值。FastWAM 对照将 WorldTrainer 的 AdamW betas 设为上游的 (0.9, 0.95)。性能进程保留上游采样和调度。

| 计划 | 训练实现与上游参考 | 保留的差异 |
| --- | --- | --- |
| [GR00T N1.7](configs/native/groot.yaml) | [LeRobot GR00T](https://github.com/huggingface/lerobot/blob/b07adcc5e3ce42c26a248236dbb3571f84c28c43/src/lerobot/policies/groot/configuration_groot.py) 的优化器预设与参数分组，按有效动作坐标归约 | 使用 LIBERO Spatial 和本地处理器。原生 LeRobot 另用单卡计划 |
| [π0.5](configs/native/pi05.yaml) | [LeRobot π0.5](https://github.com/huggingface/lerobot/blob/b07adcc5e3ce42c26a248236dbb3571f84c28c43/src/lerobot/policies/pi05/configuration_pi05.py) 的 50 步动作配置和 2.5e-5 学习率，训练专家和投影层 | 使用固定学习率，训练计数含末尾重复动作。[OpenPI 的 pi05_libero](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/training/config.py) 为 10 步、batch 256、峰值学习率 5e-5，不能混用 |
| [OpenWAM-α](configs/native/openwam_alpha.yaml) | [OpenWAM 训练配置](https://github.com/OpenWAM-Official/OpenWAM/blob/74457862cd39f4f0147e99eced627931a5617ed1/configs/train.yaml) 的 BF16、AdamW、1e-4 和权重衰减 0.01 | 使用转换后的 OpenWAM-LIBERO 原生动作数据。每卡微批从上游默认 16 调到 1，固定学习率，冻结编码器按微批搬运 |
| [Fast-WAM](configs/native/fastwam.yaml) | [FastWAM LIBERO 双相机配方](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/configs/task/libero_uncond_2cam224_1e-4.yaml) 的 1e-4 和权重衰减 0.01 | 每卡微批从 16 调到 1，使用 NVIDIA LIBERO Spatial v3、固定学习率、BF16 参数和 AdamW 状态。数据源与上游 no-noops 轨迹不同 |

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

export OPENWAM_ROOT=/path/to/OpenWAM
python -m benchmarks.training.suite --track native --models openwam_alpha --output outputs/openwam-native

export FASTWAM_ROOT=/path/to/FastWAM
python -m benchmarks.training.suite --track native --models fastwam --device cuda --output outputs/fastwam-native
```

- 外部环境需安装 PyYAML、对应训练依赖和本地缓存。LeRobot 使用 b07adcc5。π0.5 另需将 `LEROBOT_PI05_PATH` 指向同一初始权重转换的 LeRobot 目录，包含模型、配置和前后处理器，并保证分词器可离线访问。使用 `--models pi05` 运行。
- WAM 需要上游 Git 工作区、Accelerate 和 DeepSpeed。FastWAM 的原生设备选择依赖 CUDA，指定 NPU 时标为不支持。可用 `--device cuda` 同时切换两端。上游脚本可能在结束时保存大文件，需预留磁盘空间。
- 在线计时从预热后首次取批到最后一次更新完成。对稠密 Adam 系列优化器，在窗口外读取状态步数和参数摘要，要求活跃参数更新次数符合计划且全局有权重变化。窗口内按模型统计有效动作坐标、动作步或视频帧，逐步证据见各轮 rank 文件。监测计数有少量开销。条件更新、动态参数组和其他优化器需另行适配。
- 两端原生采样与调度可能不同。仅测性能时精度为 `not_run`，不计算跨框架加速比。诊断与计时使用不同进程，未隔离文件权限，不能据此认定收敛、策略成功率或 Agent 正式成绩。
- 需要排查分布式后端时可显式使用 `--track backends`，沿用双卡 Torch 与 Hyper FSDP2 计划。
