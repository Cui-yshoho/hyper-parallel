# Fast-WAM

在 LIBERO Spatial 上联合训练视频与动作专家。每个窗口取 33 步状态、32 步动作和 9 帧双相机画布。两路画面横向拼成 224 × 448。编码器冻结，在线计算文本条件和视频潜变量。

[FastWAM.forward](policy.py) 直接接收冻结编码器输出、状态、动作和补齐掩码。状态投影保留梯度，首帧不参与视频损失。训练权重仅含 `mot` 和 `proprio_encoder`。重载策略使用同一组专家做动作去噪。

## 环境与资产

使用项目内的 [LIBERO 配置](libero.yaml)、[双专家网络](dit.py)、[流匹配与动作生成](policy.py)和 [Wan 编码器适配](../wan/encoders.py)。UMT5 使用本地 PyTorch 前向，分词器使用 Transformers，VAE 使用 Diffusers 的 AutoencoderKLWan。数据读取使用 LeRobot Dataset 与 PyAV。仅官方对照进程需要 FastWAM `7faa7110`。在 `$ASSET_ROOT` 下准备以下内容。

- `hf_weights/fastwam/` 放 `libero_uncond_2cam224.pt` 和同名的 `libero_uncond_2cam224_dataset_stats.json`。
- `hf_weights/Wan2.2-TI2V-5B/` 放 `Wan2.2_VAE.pth`、`models_t5_umt5-xxl-enc-bf16.pth` 和 `google/umt5-xxl/`。
- `data/LIBERO_LeRobot_v3/libero_spatial/` 使用 7 维动作、8 维状态和两路相机。夹爪 0 闭合、1 张开。

## 跑通一次更新

从 `embodied/` 进入已配好 PyTorch 2.10、torch_npu 和 CANN 的环境，使用新的输出目录。先读[安装说明](../../../../QUICKSTART.md)和[默认配方](../../recipes/fastwam.yaml)。`--check` 只验证配置和必需文件。

```bash
python -m pip install -e .
python -m pip install einops omegaconf "diffusers==0.37.0" "transformers==5.22.2"
export ASSET_ROOT=/path/to/assets
embodied-train fastwam --check
embodied-train fastwam --steps 1 --save-every 1 --output-dir outputs/fastwam/one
embodied-train fastwam --resume outputs/fastwam/one/step-1 --steps 2 --export --output-dir outputs/fastwam/two
python -m embodied.evaluation.reload fastwam outputs/fastwam/two/export
```

检查 `outputs/fastwam/one/metrics.jsonl` 中的损失和梯度范数是否有限。重载仍需原 Wan 编码器。执行 `python -m embodied.evaluation.predict fastwam outputs/fastwam/two/export --index 96`，核对 32 × 7 动作与有效步掩码。冻结编码器独立管理，`frozen_probes=0` 符合该实现。

## 复现训练对照

在单独的参考环境安装 [FastWAM 7faa7110](https://github.com/yuantianyuan01/FastWAM/tree/7faa71108368fbb3b6885649f112af607427a2d4) 及其依赖，`FASTWAM_ROOT` 仅供参考端找到训练脚本。下方从项目环境启动，常驻文本编码器并使用两个读取进程。先核对 100 步确定性轨迹，再独立启动三轮计时，每轮预热 10 步、计时 50 步。

```bash
export FASTWAM_ROOT=/path/to/FastWAM
python -m benchmarks.training.suite --device npu --spatial --models fastwam \
  --reference-python /path/to/reference/bin/python --resident-encoders text_encoder \
  --loader '{num_workers: 2, prefetch_factor: 1}' --steps 100 --timeout 7200 --output outputs/fastwam/compare
```

[文本编码器与预取实测](../../../../benchmarks/training/README.md#fastwam-performance) · [历史对照](../../../../benchmarks/training/README.md#training-performance-1228) · [DrivingSDK 补丁实测](../../../../benchmarks/training/drivingsdk/README.md) · [模型实现说明](AGENTS.md)
