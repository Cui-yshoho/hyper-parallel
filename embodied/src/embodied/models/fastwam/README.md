# Fast-WAM

在 LIBERO Spatial 上联合训练视频与动作专家。每个窗口取 33 步状态、32 步动作和 9 帧双相机画布。两路画面横向拼成 224 × 448。编码器冻结，在线计算文本条件和视频潜变量。

## 环境与资产

使用 FastWAM `7faa7110`、LeRobot v3、PyAV、Hydra 和 Accelerate。训练使用项目内的 [LIBERO 配置](libero.yaml)。在 `$ASSET_ROOT` 下准备以下内容。

- `hf_weights/fastwam/` 放 `libero_uncond_2cam224.pt` 和同名的 `libero_uncond_2cam224_dataset_stats.json`。
- `hf_weights/Wan2.2-TI2V-5B/` 放 `Wan2.2_VAE.pth`、`models_t5_umt5-xxl-enc-bf16.pth` 和 `google/umt5-xxl/`。
- `data/LIBERO_LeRobot_v3/libero_spatial/` 使用 7 维动作、8 维状态和两路相机。夹爪 0 闭合、1 张开。

## 跑通一次更新

从 `embodied/` 进入已配好 PyTorch 2.10、torch_npu 和 CANN 的环境，使用新的输出目录。先读[安装说明](../../../../QUICKSTART.md)和[默认配方](../../recipes/fastwam.yaml)。`--check` 只验证配置和必需文件。

```bash
python -m pip install -e .
export FASTWAM_ROOT=/path/to/FastWAM
python -m pip install --no-deps -e "$FASTWAM_ROOT"
export ASSET_ROOT=/path/to/assets
embodied-train fastwam --check
embodied-train fastwam --steps 1 --export --output-dir outputs/fastwam/one
python -m embodied.evaluation.reload fastwam outputs/fastwam/one/export
```

检查 `outputs/fastwam/one/metrics.jsonl` 中的损失和梯度范数是否有限。重载仍需原 Wan 编码器。执行 `python -m embodied.evaluation.predict fastwam outputs/fastwam/one/export --index 96`，核对 32 × 7 动作与有效步掩码。冻结编码器独立管理，`frozen_probes=0` 符合该实现。

## 复现训练对照

在单卡上先核对 100 步轨迹，检查通过后再独立计时。每轮预热 10 步、计时 50 步，共三轮。使用 Bash 执行，任一步失败都会停止本组命令。

```bash
(
  set -e
  mkdir -p outputs/fastwam
  plan=outputs/fastwam/npu.yaml
  sed 's/device: cuda/device: npu/' benchmarks/training/configs/native/fastwam.yaml > "$plan"
  python -m benchmarks.training.accuracy "$plan" --trajectory --steps 100 --timeout 7200 --output outputs/fastwam/accuracy
  python -m benchmarks.training.trajectory_check outputs/fastwam/accuracy
  python -m benchmarks.training.runner "$plan" --spatial --output outputs/fastwam/performance
)
```

[文本编码器与预取实测](../../../../benchmarks/training/README.md#fastwam-performance) · [历史对照](../../../../benchmarks/training/README.md#training-performance-1228) · [DrivingSDK 补丁实测](../../../../benchmarks/training/drivingsdk/README.md) · [模型实现说明](AGENTS.md)
