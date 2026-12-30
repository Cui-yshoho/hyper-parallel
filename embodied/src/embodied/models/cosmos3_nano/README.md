# Cosmos3-Nano · DROID

[八卡训练配方](../../recipes/cosmos3_nano.yaml)从 DROID 三个相机和一条指令构建视频、初态与 32 步动作目标。每卡一个窗口，全局 batch 8。文生视频用[独立的 Generator 配方](../cosmos3_generator_edge/README.md)，视频理解用 [Nano Reasoner](../cosmos3_reasoner_nano/README.md)。

[Nano.forward 和 flow_loss](network.py) 在仓内完成双专家计算与视频、动作监督。条件帧误差为零，仍计入时间分母。补齐的动作通道不参与监督。[训练复测](../../../../benchmarks/training/README.md#modeling)记录对照范围和计时。

## 训练、续训与导出

在 `embodied/` 下安装本项目和基础组件。已验证 PyTorch 2.10.0、torch-npu 2.10.0.post7、Transformers 5.22.2、Diffusers 0.37.0、LeRobot Dataset 与 PyAV。准备下表中的本地资产，可设置 `ASSET_ROOT` 使用默认目录，或通过 `--set` 覆盖路径。训练进程无需 NVIDIA 训练包或源码。

| 配置 | 相对 `ASSET_ROOT` 的默认路径 | 内容 |
|---|---|---|
| `pretrained` | `hf_weights/Cosmos3-Nano-DCP` | 基座 `model/.metadata` 和 DCP 权重分片，或本配方的导出目录 |
| `model_args.wan_path` | `hf_weights/Wan2.2-TI2V-5B` | `Wan2.2_VAE.pth` |
| `model_args.tokenizer_path` | `hf_weights/Cosmos3-Nano/text_tokenizer` | 本地分词器与聊天模板 |
| `data.path` | `data/benchmark_slices/first_complete/droid_plus_lerobot_640x360_20260412` | 包含 `success/` 的 LeRobot 数据目录 |

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
python -m embodied.train cosmos3_nano --check
torchrun --standalone --nproc-per-node=8 -m embodied.train cosmos3_nano \
    --steps 1 --save-every 1 --output-dir outputs/nano-first
torchrun --standalone --nproc-per-node=8 -m embodied.train cosmos3_nano \
    --steps 2 --resume outputs/nano-first/step-1 --export --output-dir outputs/nano-restored
```

逐元素复核时，两次运行都需开启确定性算法。可将上方各条 `torchrun` 命令中的 `-m embodied.train` 替换为 `--no-python python -c 'import torch; from embodied.train import main; torch.use_deterministic_algorithms(True); main()'`。Benchmark 会自动开启此选项。

`--resume` 使用相同的设备数、资产和更新设置，恢复主权重、Adam 两阶矩、EMA、组学习率和随机状态。`--steps` 是最终更新数。导出目录保存最新模型权重和频率校验值。把 `pretrained` 指向 `outputs/nano-restored/export` 可加载已训练的动作头并启动新的优化器。训练断点和导出权重用途不同。八卡完整断点约 133 GiB，导出还需约 55 GiB 和足够的主机内存。

[数据处理](droid.py)按轨迹分卡并跳过不能构成 33 帧窗口的片段。Diffusers 的 Wan 编码器按 1、24、8 帧处理，保留因果缓存。同一时刻的视频和动作共享噪声强度，首帧和初态作为条件。[双专家](network.py)使用冻结的文本分支和可训练的生成分支。八卡 PyTorch FSDP2 在分片后加载 DCP，优化器更新 405 个生成参数和 5 个动作参数。动作头学习率是主组的 5 倍。

## 复跑参考端

以下仅用于[官方对照](../../../../benchmarks/training/cosmos3_nano.py)或首次从原始权重转换 DCP。保留 NVIDIA Cosmos Framework `b52271d8` 的独立参考环境。`WORLD_PYTHON` 指向上文的独立训练解释器。参考端从 NVIDIA 源码根目录运行，以便读取相对路径的实验配置。

```bash
export COSMOS_ROOT=/path/to/cosmos-framework
export PYTHONPATH="$PWD:$PWD/src:$COSMOS_ROOT:${PYTHONPATH:-}"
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

在同一终端执行。第一条检查两步，第二条在 100 步逐步对照通过后开始三轮计时。省略 `--standalone-python` 可复跑两端共享 NVIDIA 执行器的历史对照。

```bash
cd "$COSMOS_ROOT"
python -m benchmarks.training.cosmos3_nano --standalone-python "$WORLD_PYTHON" --accuracy --accuracy-steps 2 --output outputs/nano-check
python -m benchmarks.training.cosmos3_nano --standalone-python "$WORLD_PYTHON" --accuracy-steps 100 --output outputs/nano-bench
```

- 查看 `accuracy/{cosmos_step,worldtrainer}/rank-*-step-*.json`。首先核对三路视频、动作、文本和初始化频率的哈希。随后比较分项损失、梯度范数、梯度分片、更新后的权重和 Adam 两阶矩抽样。
- 查看 `performance/comparison.json`。每轮预热 10 步，再计时 50 步。全局吞吐为 400 除以最慢卡耗时，峰值显存取所有卡的最大值。
- 这里测量 DROID 联合训练。纯视频生成和 LIBERO 策略成功率需分别评估。[Edge](../cosmos3_edge/README.md) 使用另一个模型、数据集和训练框架。

[精度、吞吐与断点实测](../../../../benchmarks/training/README.md#nano-standalone) · [DrivingSDK 补丁实测](../../../../benchmarks/training/drivingsdk/README.md) · [初始化与分片细节](AGENTS.md)
