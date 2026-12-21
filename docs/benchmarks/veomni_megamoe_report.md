# VeOmni + Hyper MegaMoE 实验报告

## 1. 核心结论

- **性能**　训练 Qwen3.5-35B-A3B 时，启用 MegaMoE 后，Torch FSDP2 的平均步时缩短 **11.41%**，Hyper FSDP 的平均步时缩短 **10.63%**。
- **精度**　Hyper FSDP 的 200 步整模确定性训练中，MegaMoE 与原生 MoE 的 Loss 和 Grad Norm 逐步对齐。

## 2. 启用方式

在已集成 [VeOmni PR #1545](https://github.com/ByteDance-Seed/VeOmni/pull/1545) 的 Ascend 环境中，激活 CANN 并从 [PyPI](https://pypi.org/project/hyper-multicore/0.5.0/) 安装 HyperMulticore。

```bash
source /path/to/cann/set_env.sh
python -m pip install hyper-multicore==0.5.0
source "$(command -v hyper_multicore_set_env.bash)"
```

在启用专家并行（EP > 1）的训练配置中，将原生 MoE 的 `fused_npu` 改为 `fused_hyper_megamoe`。

```yaml
model:
  ops_implementation:
    moe_implementation: fused_hyper_megamoe
```

## 3. 实验配置

| 项目 | 设置 |
| --- | --- |
| 硬件与模型 | 单机 16 卡 Ascend A3，Qwen3.5-35B-A3B |
| 软件环境 | Python 3.12，PyTorch 2.10.0，torch-npu 2.10.0.post7，CANN 9.2.0，Transformers 5.24.1，HyperMulticore 0.5.0 |
| 并行策略 | Torch FSDP2 或 Hyper FSDP，EP=4，SP=1，普通参数分片数 16，专家参数分片数 4，`expert_fsdp_shard_dim=1` |
| 通信 | Torch FSDP2 使用原生通信。Hyper FSDP 前后向预取深度均为 1，仅开启 ViT 通信融合 |
| 训练配置 | 序列长度 8,192，全局批量 16，微批量 1，BF16 参数，FP32 归约，非重入完全重算 |
| 优化器 | AdamW，学习率从 1e-5 按余弦调度降至 1e-7，最大梯度范数 1.0 |

精度测试使用 Hyper FSDP，额外开启确定性训练，设置 `train.enable_full_determinism=true`、`train.seed=42`，并在启动前配置以下环境变量。

```bash
export HCCL_DETERMINISTIC=strict
export NPU_DETERMINISTIC=1
export PYTHONHASHSEED=42
```

各组从相同的预训练权重开始，按相同顺序读取数据。训练样本由 LLaVA 图文、LLaVA-Video 视频和 Tulu-3 SFT 对话拼接而成，每条包含两张图片和 20 帧视频。性能测试使用 320 条序列，精度测试使用 3,200 条序列，部分图像和视频重复使用。

## 4. 性能

**Hyper FSDP + MegaMoE 平均步时最短，为 3.5992 秒**，比 Torch FSDP2 + 原生 MoE 缩短 **14.48%**。同样启用 MegaMoE 时，Hyper FSDP 比 Torch FSDP2 的平均步时缩短 3.46%。

| 方案 | 平均步时（秒） | 中位步时（秒） | 较同框架原生 MoE 缩短 | 较统一基线缩短 | 峰值显存（GiB，已分配 / 预留） |
| --- | ---: | ---: | ---: | ---: | ---: |
| Torch FSDP2 + 原生 MoE | 4.2084 | 4.2072 | — | 基线 | 38.46 / 44.06 |
| Torch FSDP2 + MegaMoE | 3.7283 | 3.7291 | **11.41%** | 11.41% | 38.42 / 44.18 |
| Hyper FSDP + 原生 MoE | 4.0274 | 4.0261 | — | 4.30% | 38.77 / 44.04 |
| Hyper FSDP + MegaMoE | 3.5992 | 3.5933 | **10.63%** | 14.48% | 38.83 / 44.05 |

统一基线为 Torch FSDP2 + 原生 MoE。两列降幅均按第 11–20 步的平均步时计算。

每组训练 20 步，前 10 步用于预热。第 11–20 步以每步最慢的 rank 为准，计算平均步时和中位步时。显存取所有 rank 在整个训练过程中的峰值。

## 5. 精度

下图展示 Hyper FSDP 下两组训练的 Loss、Grad Norm 及逐步差值。

![原生 MoE 与 MegaMoE 的 200 步 Loss 和 Grad Norm 曲线及逐步差值](assets/megamoe_hyper_fsdp_precision.png)

## 附录

- [Torch FSDP2 训练耗时（CSV）](assets/csv/megamoe_torch_fsdp2_step_time.csv)
- [Hyper FSDP 训练耗时（CSV）](assets/csv/megamoe_hyper_fsdp_step_time.csv)
- [Hyper FSDP 200 步 Loss、Grad Norm 及逐步差值（CSV）](assets/csv/megamoe_hyper_fsdp_precision.csv)
