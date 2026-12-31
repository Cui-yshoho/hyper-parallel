# Cosmos3-Edge

使用对齐 OpenWAM `single_system/vanilla` 的仓内单系统实现 在 OpenWAM-LIBERO 上联合训练视频与动作。每个窗口输入初始状态、9 帧双相机画布和 32 步动作。理解分支与 VAE 冻结。时间投影保持 FP32，其余训练参数用 BF16。

[EdgeWAM](model.py) 复用 [JointWAM.forward](../openwam_alpha/flow.py) 的加噪、掩码与分项归约。预测使用[单系统主干](backbone.py)，时间投影单独分片。

## 环境与资产

使用 [Diffusers 6ad35739](https://github.com/huggingface/diffusers/tree/6ad357395d936c4d27347463f938cdbb400a6e59) 的 Wan VAE 和基础层，视频主干使用[仓内 Cosmos3OmniTransformer](../modeling_cosmos3.py)，另需 Transformers 5.22.2、PyArrow、PyAV、Pillow、einops、OmegaConf 和 Accelerate。独立训练、续训与导出重载均无需安装 OpenWAM。历史导出若缺少模型配置，需同时提供下述基座。在 `$ASSET_ROOT` 下准备以下内容。

- `hf_weights/Cosmos3-Edge/` 保留 NVIDIA 的 `transformer/`、`vae/` 和 `text_tokenizer/`。
- `data/OpenWAM-LIBERO/` 使用[与 α 一致的转换数据](../openwam_alpha/README.md)，检查 10 维动作、相机顺序和归一化统计。

## 跑通一次更新

从 `embodied/` 进入已配好 PyTorch 2.10、torch_npu 和 CANN 的环境，使用新的输出目录。先读[安装说明](../../../../QUICKSTART.md)和[默认配方](../../recipes/cosmos3_edge.yaml)。`--check` 只验证配置和必需文件。

```bash
python -m pip install -e .
export ASSET_ROOT=/path/to/assets
embodied-train cosmos3_edge --check
embodied-train cosmos3_edge --steps 1 --export --output-dir outputs/cosmos3_edge/one
python -m embodied.evaluation.reload cosmos3_edge outputs/cosmos3_edge/one/export
```

检查 `outputs/cosmos3_edge/one/metrics.jsonl` 中的损失和梯度范数是否有限。检查视频和动作分项、有效帧数和梯度范数。导出保留分词器、动作转换及归一化信息。重载成功只验证导出路径。NVIDIA DROID 的八卡结果见 [Nano](../cosmos3_nano/README.md)。

## 复现训练对照

参考环境使用 OpenWAM `74457862` 和 Diffusers 0.37.0。两端需要分开安装 Diffusers，避免将另一环境的包加入 `PYTHONPATH`。在单卡上先核对 100 步轨迹，检查通过后再独立计时。每轮预热 10 步、计时 50 步，共三轮。使用 Bash 执行，任一步失败都会停止本组命令。

```bash
(
  set -e
  export OPENWAM_ROOT=/path/to/OpenWAM
  ref=/path/to/reference-env/bin/python
  plan=benchmarks/training/configs/native/cosmos3_edge.yaml
  python -m benchmarks.training.accuracy "$plan" --reference-python "$ref" --trajectory --steps 100 --timeout 7200 --output outputs/cosmos3_edge/accuracy
  python -m benchmarks.training.trajectory_check outputs/cosmos3_edge/accuracy
  python -m benchmarks.training.runner "$plan" --reference-python "$ref" --spatial --output outputs/cosmos3_edge/performance
)
```

[精度范围与性能数据](../../../../benchmarks/training/README.md#edge-wam-standalone) · [DrivingSDK 补丁实测](../../../../benchmarks/training/drivingsdk/README.md) · [模型实现说明](AGENTS.md)
