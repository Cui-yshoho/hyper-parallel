# 具身训练基准

用同一模型、同一份配方和相同的分片布局比较 Torch 与 Hyper FSDP2。先检查训练更新，再单独测吞吐和显存。精度抽检和性能计时在独立进程中从头开始，均不写训练检查点。

## 在昇腾上运行

从 `embodied/` 目录执行，按 [QUICKSTART.md](../../QUICKSTART.md) 安装项目、模型依赖和 HyperParallel，设置 `ASSET_ROOT` 并提供两张空闲卡。由工具启动 torchrun。输出目录须为新目录。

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

默认先做 2 步精度对照。通过后，每个后端预热 10 步、测量 50 步，独立重复 3 轮。某个模型精度不一致或缺少证据时，跳过该模型计时，最终返回非零退出码。`--phase accuracy --steps 5` 可单独延长精度检查。`--phase performance` 仅测性能，精度栏标为 `not_run`。`--timeout` 是每次子进程启动后的最长秒数，默认 3600。

## 配置口径

四个 SFT 计划固定两张 NPU、数据并行度 2、每卡微批 1、累积 1、全局 batch 2、种子 42。使用项目内已验证过短程更新的规格。两端只切换分布式后端，模型的冻结范围、精度、优化器与动作定义沿用同一份 WorldTrainer Recipe。**这是双后端同配置实验，不能当作官方完整微调复现。**

| 计划 | 训练实现与上游参考 | 保留的差异 |
| --- | --- | --- |
| [GR00T N1.7](configs/groot.yaml) | [LeRobot GR00T](https://github.com/huggingface/lerobot/blob/b07adcc5e3ce42c26a248236dbb3571f84c28c43/src/lerobot/policies/groot/configuration_groot.py) 的优化器预设与参数分组，按有效动作坐标归约 | 使用 LIBERO Spatial 和本地处理器。原生 LeRobot 另用单卡计划 |
| [π0.5](configs/pi05.yaml) | [LeRobot π0.5](https://github.com/huggingface/lerobot/blob/b07adcc5e3ce42c26a248236dbb3571f84c28c43/src/lerobot/policies/pi05/configuration_pi05.py) 的 50 步动作配置和 2.5e-5 学习率，训练专家和投影层 | 使用固定学习率，训练计数含末尾重复动作。[OpenPI 的 pi05_libero](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/training/config.py) 为 10 步、batch 256、峰值学习率 5e-5，不能混用 |
| [OpenWAM-α](configs/openwam_alpha.yaml) | [OpenWAM 训练配置](https://github.com/OpenWAM-Official/OpenWAM/blob/74457862cd39f4f0147e99eced627931a5617ed1/configs/train.yaml) 的 BF16、AdamW、1e-4 和权重衰减 0.01 | 使用转换后的 OpenWAM-LIBERO 原生动作数据。每卡微批从上游默认 16 调到 1，固定学习率，冻结编码器按微批搬运 |
| [Fast-WAM](configs/fastwam.yaml) | [FastWAM LIBERO 双相机配方](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/configs/task/libero_uncond_2cam224_1e-4.yaml) 的 1e-4 和权重衰减 0.01 | 每卡微批从 16 调到 1，使用 NVIDIA LIBERO Spatial v3、固定学习率、BF16 参数和 AdamW 状态。数据源与上游 no-noops 轨迹不同 |

## 如何检查差异

- 查看 `results.csv`。每个模型、后端占一行。末步 loss、裁剪前全局梯度范数来自精度进程。误差列是跨 rank 和更新步的最大绝对差，两端共用。性能列为各轮全局样本吞吐的中位数、最小值、最大值，以及所有轮次的最大显存字节数。缺失结果留空。CPU 自检的显存零值表示无加速卡。
- 查看 `<模型>/accuracy/accuracy.json`。出现差异时按 rank、步号和字段定位。两端独立读取原始样本，逐字段比较原始数据、处理后输入和掩码的摘要、前向前随机状态、窗口与有效计数。相同随机状态不保证底层算子产生相同噪声。当前没有注入外部噪声或时间步。
- 逐步比较总损失、模型返回的分项指标和裁剪前梯度范数。按参数名在每个本地分片抽取最多 16 个位置，对照初值、裁剪后梯度、参数增量和 Adam 两阶矩。抽检已注册冻结参数是否变化。外置编码器不在参数抽检范围。无有效更新证据不能通过。`sampled_match` 仅表示抽检一致，不能证明全量权重一致、收敛或 LIBERO 成功率达标。
- 默认零容差。仅当验证协议已指定容差时，单独调用下方精度入口并传入 `--atol`、`--rtol`。浮点误差上限为 `atol + rtol × abs(Torch 参考值)`。掩码、输入摘要、窗口、计数、初始权重抽样及配置保持严格比较。不同分片布局不作逐片比较。
- 原始记录位于 `accuracy/{reference,candidate}/trace-<rank>.jsonl`。性能结果在 `performance/comparison.json`，各轮配置、命令和日志在 `performance/<后端>/<轮次>/`。抽检记录含少量参数和梯度值，应按训练资产权限保存。

```bash
python -m benchmarks.training.accuracy benchmarks/training/configs/groot.yaml --output outputs/groot-accuracy
python -m benchmarks.training.runner benchmarks/training/configs/groot.yaml --output outputs/groot-perf
```

## 单卡外部参考

```bash
python -m benchmarks.training.runner benchmarks/training/configs/groot_single.yaml \
  --lerobot-python /path/to/lerobot-env/bin/python --output outputs/groot-native
```

外部环境需准备 LeRobot b07adcc5 的 GR00T 扩展、Accelerate、PyYAML 与本地模型和处理器缓存。该计划比较单卡 WorldTrainer 与原生 LeRobot 的在线训练窗口。采样、预处理和调度可能不同，当前不参与双后端逐步精度判定，也不自动发布加速比。
