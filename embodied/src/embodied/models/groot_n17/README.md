# GR00T N1.7

在 LIBERO Spatial 上微调动作策略。视觉和语言主干冻结，更新动作模块与投影。原始 7 维动作经过处理器后按有效坐标计算损失。[仓内处理器](processor.py)接收[本地轨迹窗口](../../data/lerobot_v3.py)。[网络](network.py)读取[仓内 Qwen3-VL](../modeling_qwen3_vl.py) 选定层归一化前的输出，交给[动作 DiT](dit.py)，配方按衰减分组构建 PyTorch AdamW。复现 NVIDIA 模型数值时使用 Isaac 配方。

[GR00T.forward](model.py) 在仓内组织状态丢弃、动作加噪、时间离散化和 DiT 预测。噪声位于时间零点，速度目标为动作减噪声。`action_mask` 同时决定损失分母与 WorldTrainer 的有效坐标数。Isaac 路径在动作头单独选择 `randn`。

## 环境与资产

准备 PyArrow、PyAV、OpenCV、Transformers 5.22.2 和 Diffusers 0.37.0。WorldTrainer 无需安装 LeRobot 或 Isaac-GR00T。在 `$ASSET_ROOT` 下准备以下内容。

- `hf_weights/GR00T-N1.7-3B/` 放 NVIDIA 初始权重、`config.json` 和 `embodiment_id.json`。已经导出的微调策略仅用于重载和评测。
- `hf_weights/Cosmos-Reason2-2B-processor/` 放配套分词器、视觉处理配置及主干 `config.json`。
- `data/LIBERO_LeRobot_v3/libero_spatial/` 放带任务、视频和轨迹的 LeRobot v3 数据。

## 跑通一次更新

从 `embodied/` 进入已配好 PyTorch 2.10、torch_npu 和 CANN 的环境，使用新的输出目录。先读[安装说明](../../../../QUICKSTART.md)和[默认配方](../../recipes/groot_n17.yaml)。`--check` 只验证配置和必需文件。

```bash
python -m pip install -e .
export ASSET_ROOT=/path/to/assets
embodied-train groot_n17 --check
embodied-train groot_n17 --steps 1 --export --output-dir outputs/groot_n17/one
python -m embodied.evaluation.reload groot_n17 outputs/groot_n17/one/export
```

检查 `outputs/groot_n17/one/metrics.jsonl` 中的损失和梯度范数是否有限。核对首个窗口的 episode、frame、动作掩码和有效坐标数。默认按种子打乱，复现顺序训练时加 `--set training.shuffle=false`。重载验证权重和处理器。闭环结果见[双端配对评测](../../../../benchmarks/training/README.md#groot-ddp)，仅适用于对应的八卡 DDP 配方。

## 复现训练对照

先在另一个环境准备 LeRobot `b07adcc5` 的训练入口。使用同一训练集和独立数据处理，双方按相同顺序读取不含留出轨迹的窗口，逐步对照 100 次更新，再各跑三轮端到端计时。

```bash
python -m benchmarks.training.suite --device npu --spatial --models groot \
  --reference-python /path/to/lerobot/bin/python --output outputs/groot_n17/online
```

在独立环境安装 Isaac-GR00T `83485ee4`、Transformers 4.57.3、Diffusers 0.35.1，用 `ISAAC_PYTHON` 指向该环境的 Python。两端都需能导入本项目。先采集 100 步模型输入，再由上游执行前反向和更新。回放计时不含读盘、解码和预处理。

```bash
capture=outputs/groot_n17/isaac
python -m benchmarks.training.official capture --model isaac --steps 100 --output "$capture"
"$ISAAC_PYTHON" -m benchmarks.training.official compare --output "$capture"
```

[精度范围与性能数据](../../../../benchmarks/training/README.md#training-performance-1228) · [DrivingSDK 补丁实测](../../../../benchmarks/training/drivingsdk/README.md) · [模型实现说明](AGENTS.md)
