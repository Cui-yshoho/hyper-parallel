# Cosmos3-Nano 的 DROID 训练对照

本目录提供 NVIDIA [Cosmos Framework 的 DROID 配方](https://github.com/NVIDIA/cosmos-framework/blob/b52271d822c7559a255a7874011e6a2e115735fc/docs/action_policy_droid_posttrain.md)与 WorldTrainer 的八卡更新对照。另一个 [Cosmos3-Edge 配方](../cosmos3_edge/AGENTS.md)使用 OpenWAM、LIBERO 和不同权重，两套结果分别报告。

日常训练、续训和导出使用[独立配方](README.md)，无需 Cosmos Framework。下文的 NVIDIA 环境用于重跑参考端与历史共享执行器。传入 `--standalone-python` 可用另一解释器运行独立候选端。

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

## 复跑

```bash
# 只跑两个更新步骤
python -m benchmarks.training.cosmos3_nano --accuracy --output outputs/nano-check

# 用新目录完整运行，精度对照通过后才会启动计时
python -m benchmarks.training.cosmos3_nano --output outputs/nano-bench
```

[八卡入口](../../../../benchmarks/training/cosmos3_nano.py)使用单机 FSDP2，每卡一个打包样本，全局 batch 8，固定种子 42。两端共享 NVIDIA 的在线数据加载、模型构造、损失、分片、梯度裁剪与分组优化器。参考侧直接调用 NVIDIA executor 的训练步骤并执行反向和更新，候选侧使用 WorldTrainer。按原配方加载 DCP 基座并重新初始化动作投影及模态嵌入。保留学习率调度、动作头的学习率倍率和 EMA。禁止在已初始化其他训练框架的进程中直接调用适配函数。

[昇腾适配](../../../../benchmarks/training/adapters/cosmos_npu.py)只在独立工作进程内启用。使用 BF16、确定性算法、PyTorch AdamW、NCDHW 的 Wan 编码器、昇腾融合注意力和 HCCL。小型 FP64 模态统计通过 Gloo 在 CPU 上规约。关闭 CUDA 编译、图像增强和随机丢弃提示词。启用上游的可迭代数据集，以种子 42 打乱轨迹后按卡分配，轨迹内部顺序读取。除预取首条提示外，数据种子为 `42 + step × 8 + rank`。扩散时间用 `step × 65536 + rank`，噪声流再偏移 32768，step 从 0 开始。模型分片由 NVIDIA 管理，本次不比较 Hyper FSDP2，也不推断官方多机 GPU 训练速度。

检查 `accuracy/{cosmos_step,worldtrainer}/rank-*-step-*.json`。每步、每卡比对视频、动作和文本的哈希，检查总损失、分项损失、裁剪前梯度范数、梯度分片及更新后的参数与两阶矩抽样。若多张卡重复读取同一个视频和动作窗口，或两端出现差异，立即中止。计时每轮从同一基座独立启动，默认预热 10 步、计时 50 步，各运行 3 轮。吞吐由最慢卡的窗口耗时计算，峰值分配显存取所有卡的最大值。每轮保留 Adam 更新计数、实际监督量与各卡计时，结果在 `performance/comparison.json`。短程对照不判断长期收敛或策略成功率。
