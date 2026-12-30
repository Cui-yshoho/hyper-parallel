# π0.5

在 LIBERO Spatial 上训练动作专家和投影，冻结 PaliGemma。训练窗口为 50 步。LeRobot 按 7 维动作求均值，OpenPI 按补齐后的 32 维求均值。两条曲线和吞吐分别记录。

[PI05.forward](model.py) 采样噪声和扩散时间，`flow_loss` 按掩码与位置连接视觉语言前缀和动作后缀。噪声位于时间终点，速度目标为噪声减动作。[仓内处理器](processor.py)负责图像、分词与分位数归一化。[双分支网络](network.py)用 Transformers 的 PaliGemma 和 Gemma 组织联合注意力，保留单观测、无 RTC 前缀的训练配方。

## 环境与资产

训练使用 LeRobot `b07adcc5` 的数据集、Transformers 5.22.2 和 PaliGemma 分词器。无需 LeRobot Policy、训练脚本或 OpenPI 源码。在 `$ASSET_ROOT` 下准备以下内容。

- `hf_weights/pi05_libero_base/` 放 OpenPI 格式的基座，`hf_weights/pi05-paligemma-tokenizer/` 放分词器。
- `data/LIBERO_LeRobot_v3/libero_spatial/` 需要双相机数据和 `meta/pi05_stats.json`。用训练集统计状态与动作各维的 q01、q99。腕部相机映射为 `image2`。

## 跑通一次更新

从 `embodied/` 进入已配好 PyTorch 2.10、torch_npu 和 CANN 的环境，使用新的输出目录。先读[安装说明](../../../../QUICKSTART.md)和[默认配方](../../recipes/pi05.yaml)。`--check` 只验证配置和必需文件。

```bash
python -m pip install -e .
export ASSET_ROOT=/path/to/assets
embodied-train pi05 --check
embodied-train pi05 --steps 1 --export --output-dir outputs/pi05/one
python -m embodied.evaluation.reload pi05 outputs/pi05/one/export
```

检查 `outputs/pi05/one/metrics.jsonl` 中的损失和梯度范数是否有限。保留原分词器路径。离线检查可执行 `python -m embodied.evaluation.predict pi05 outputs/pi05/one/export --index 96`。训练损失包含末端重复动作，离线统计只覆盖真实动作步。

## 复现训练对照

在独立环境安装 OpenPI `215abfb2`、Transformers 4.53.2 和上游 transformers_replace，用 `OPENPI_PYTHON` 指向该环境的 Python。两端都需能导入本项目。先采集 100 步模型输入，再由上游执行前反向和更新。回放计时不含读盘、解码和预处理。

```bash
capture=outputs/pi05/openpi
python -m benchmarks.training.official capture --model openpi --steps 100 --output "$capture"
"$OPENPI_PYTHON" -m benchmarks.training.official compare --output "$capture"
```

另测 LeRobot 独立在线训练时，先在参考环境中生成参考权重与数据视图。保留原数据集，视图的 `meta/stats.json` 补入与 `pi05_stats.json` 相同的 q01 和 q99。

```bash
python -m benchmarks.training.prepare_pi05 --output outputs/pi05/assets
export ASSET_ROOT="$PWD/outputs/pi05/assets"
export LEROBOT_PI05_PATH="$ASSET_ROOT/lerobot_pi05"
```

在项目环境中沿用上述资产变量并设置 `LEROBOT_PYTHON` 指向参考环境解释器。在单卡上先核对 100 步轨迹，检查通过后再独立计时。每轮预热 10 步、计时 50 步，共三轮。使用 Bash 执行，任一步失败都会停止本组命令。

```bash
(
  set -e
  plan=benchmarks/training/configs/native/pi05.yaml
  python -m benchmarks.training.accuracy "$plan" --reference-python "$LEROBOT_PYTHON" --trajectory --steps 100 --timeout 7200 --output outputs/pi05/accuracy
  python -m benchmarks.training.trajectory_check outputs/pi05/accuracy
  python -m benchmarks.training.runner "$plan" --reference-python "$LEROBOT_PYTHON" --spatial --output outputs/pi05/performance
)
```

[精度范围与性能数据](../../../../benchmarks/training/README.md#training-performance-1228) · [DrivingSDK 补丁实测](../../../../benchmarks/training/drivingsdk/README.md) · [模型实现说明](AGENTS.md)
