# Cosmos3-Nano · DROID

在单机 8 张昇腾卡上比较 NVIDIA Cosmos Framework `b52271d8` 的训练步骤与 WorldTrainer。每卡一个打包样本，全局 batch 8，使用三相机视频和动作联合监督。两端共享 NVIDIA 执行器，分别进行反向、梯度裁剪与优化器更新。该配方使用[独立入口](../../../../benchmarks/training/cosmos3_nano.py)和 [TOML 配置](../../../../benchmarks/training/configs/cosmos3_nano.toml)。

## 环境与资产

在独立环境中安装本项目、PyTorch、torch_npu、LeRobot 和上述版本 Cosmos Framework 的训练依赖。保留 NVIDIA 代码仓库中的实验配置。需要本机 8 张可用的昇腾卡，设备顺序由 `ASCEND_RT_VISIBLE_DEVICES` 指定。使用本地文件，在 `embodied/` 设置以下变量。

```bash
export COSMOS_ROOT=/path/to/cosmos-framework
export PYTHONPATH="$PWD:$COSMOS_ROOT:${PYTHONPATH:-}"
export COSMOS_CKPT=/path/to/Cosmos3-Nano
export WAN_VAE_PATH=/path/to/Wan2.2_VAE.pth
export DROID_ROOT=/path/to/droid_plus_lerobot_640x360_20260412
export BASE_CHECKPOINT_PATH=/path/to/cosmos3-nano-dcp
export IMAGINAIRE_OUTPUT_ROOT="$PWD/outputs/cosmos-framework"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
```

- [Cosmos3-Nano 权重](https://huggingface.co/nvidia/Cosmos3-Nano/tree/2cb71cf6eccc2a8146b1fe1de958835cdb6266d1) 使用公开 Diffusers 目录，保留根目录配置、七个 transformer 分片、视觉编码器、分词器和 VAE 等子目录。训练时按上游配方单独加载 Wan2.2 VAE。
- [DROID 数据](https://huggingface.co/datasets/nvidia/Cosmos3-DROID/tree/5c11a20accb11497270a5247a7f1e66ad04c956c) 的根目录下需有 `success/`。先检查三个视角、初始状态、关节和夹爪动作。输入对照关闭增强，独立读取原始 640×360 相机帧。实际训练还会执行 NVIDIA 的分辨率变换、动作填充、提示词分词和序列打包。

```bash
python -m benchmarks.training.droid_windows "$DROID_ROOT" --windows 4

# 首次使用时转换权重，输出目录选择新路径。
(
  cd "$COSMOS_ROOT"
  COSMOS_DEVICE=cpu python -m cosmos_framework.scripts.convert_model_to_dcp \
    --checkpoint-path "$COSMOS_CKPT" -o "$BASE_CHECKPOINT_PATH"
)
```

## 先检查输入，再跑计时

在 `embodied/` 中运行一次下方命令，入口会启动八卡进程。每次指定新目录。第一条只对照两步，第二条按本轮基线对照 100 步，检查通过后自动开始三轮计时。

```bash
python -m benchmarks.training.cosmos3_nano --accuracy --accuracy-steps 2 --output outputs/nano-check
python -m benchmarks.training.cosmos3_nano --accuracy-steps 100 --output outputs/nano-bench
```

- 查看 `accuracy/{cosmos_step,worldtrainer}/rank-*-step-*.json`。首先核对三路视频、动作、文本和初始化频率的哈希。随后比较分项损失、梯度范数、梯度分片、更新后的权重和 Adam 两阶矩抽样。
- 查看 `performance/comparison.json`。每轮预热 10 步，再计时 50 步。全局吞吐为 400 除以最慢卡耗时，峰值显存取所有卡的最大值。
- 这里测量 DROID 联合训练。纯视频生成和 LIBERO 策略成功率需分别评估。[Edge](../cosmos3_edge/README.md) 使用另一个模型、数据集和训练框架。

[精度与吞吐](../../../../benchmarks/training/README.md#training-performance-1228) · [DrivingSDK 补丁实测](../../../../benchmarks/training/drivingsdk/README.md) · [初始化与分片细节](AGENTS.md)
