# OpenWAM-α

在 OpenWAM-LIBERO 上联合训练视频与动作。每路相机按 4 帧间隔采样 9 帧，拼成 384 × 320 画布。每个窗口含 32 步动作，投影到 80 维后仅前 10 维为原生控制量。文本编码器与 VAE 冻结，完成在线编码后卸载。

## 环境与资产

使用 OpenWAM `74457862`、LeRobot v3、PyAV、Pillow 和 Accelerate。在 `$ASSET_ROOT` 下准备以下内容。

- `hf_weights/OpenWAM-Alpha-Pretrain-Foundation-Model/` 放完整的预训练目录及配置。
- `data/OpenWAM-LIBERO/` 需要转换后的 `native_delta_eef10` 动作、`meta/conversion.json` 和可信来源的 `meta/libero_normalization_stats.npy`。后者含 NumPy 对象。原始 7 维轨迹需要先转换，夹爪范围为 −1 至 +1。

## 跑通一次更新

从 `embodied/` 进入已配好 PyTorch 2.10、torch_npu 和 CANN 的环境，使用新的输出目录。先读[安装说明](../../../../QUICKSTART.md)和[默认配方](../../recipes/openwam_alpha.yaml)。`--check` 只验证配置和必需文件。

```bash
python -m pip install -e .
export OPENWAM_ROOT=/path/to/OpenWAM
python -m pip install --no-deps -e "$OPENWAM_ROOT"
export ASSET_ROOT=/path/to/assets
embodied-train openwam_alpha --check
embodied-train openwam_alpha --steps 1 --export --output-dir outputs/openwam_alpha/one
python -m embodied.evaluation.reload openwam_alpha outputs/openwam_alpha/one/export
```

检查 `outputs/openwam_alpha/one/metrics.jsonl` 中的损失和梯度范数是否有限。同时检查有效视频帧、动作掩码和两项损失。日志中的分项已经包含各自的权重。重载只检查导出权重，实际控制还需要策略服务。

## 复现训练对照

在单卡上先核对 100 步轨迹，检查通过后再独立计时。每轮预热 10 步、计时 50 步，共三轮。使用 Bash 执行，任一步失败都会停止本组命令。

```bash
(
  set -e
  plan=benchmarks/training/configs/native/openwam_alpha.yaml
  python -m benchmarks.training.accuracy "$plan" --trajectory --steps 100 --timeout 7200 --output outputs/openwam_alpha/accuracy
  python -m benchmarks.training.trajectory_check outputs/openwam_alpha/accuracy
  python -m benchmarks.training.runner "$plan" --spatial --output outputs/openwam_alpha/performance
)
```

[精度范围与性能数据](../../../../benchmarks/training/README.md#training-performance-1228) · [DrivingSDK 补丁实测](../../../../benchmarks/training/drivingsdk/README.md) · [模型实现说明](AGENTS.md)
