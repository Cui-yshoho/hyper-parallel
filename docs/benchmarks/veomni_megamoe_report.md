# VeOmni＋Hyper MegaMoE 实验报告

## 1. 核心结论

- **性能**：固定分片与通信融合配置，开启 MegaMoE 后，Torch FSDP2 和 Hyper FSDP 的平均步时分别缩短 **8.71%** 和 **16.03%**。
- **精度**：Torch FSDP2 的 200 步确定性对照中，MegaMoE 与原生 MoE 的收敛趋势一致。第 200 步，rank 0 的 loss 和 grad_norm 分别降至 **10⁻⁸** 和 **10⁻⁶** 量级。

## 2. 使用方式

**安装算子包**

MegaMoE 由独立的 `hyper-multicore` 包提供。在 VeOmni 的 Python 环境中装好运行依赖，选用与 Python、CPU 架构、Torch、torch_npu 和 CANN 匹配的预编译 wheel。安装并激活后，MegaMoE 启动时无需现场编译。 [HyperMulticore 构建与安装指南](https://github.com/mindspore-ai/hyper-multicore/blob/master/docs/build.md)

本次三轮实测中，从启动命令到进入训练循环，原生 MoE 和 MegaMoE 的中位耗时均约为 47 秒。

```bash
source /path/to/cann/set_env.sh
python -m pip install --no-deps "/path/to/hyper_multicore-<version>-<python>-<abi>-<platform>.whl"
source "$(command -v hyper_multicore_set_env.bash)"
```

**启用 MegaMoE**

使用包含 MegaMoE 适配的 VeOmni 版本，在训练 YAML 中添加以下配置，再按原来的方式启动训练。适用于 Ascend 上 EP > 1 的 BF16 MoE 训练，可搭配 Torch FSDP2 或 Hyper FSDP。 [VeOmni MegaMoE 适配说明](https://github.com/Cui-yshoho/VeOmni/blob/4d09d107df5b2f1b174b235ecee86c7a124d20e0/veomni/ops/README.md#hyper-megamoe)

```yaml
model:
  ops_implementation:
    moe_implementation: fused_hyper_megamoe
```

## 3. 性能和显存

**Qwen3.5-35B-A3B，单机 16 卡，8K tokens/rank，SP=1、EP=4，FSDP shard=16、expert FSDP shard=4，GBS=16。**

各组使用完整预训练权重、平衡合成多模态数据、AdamW 和非重入完全重算。下表 Hyper FSDP 的前后向预取深度均为 1，`comm_fusion=false`、`comm_fusion_vit=true`、`expert_fsdp_shard_dim=0`。

| 方案 | 平均步时（s） | 步时变化（较 Torch FSDP2＋原生 MoE） | 峰值 allocated / reserved（GiB） |
| --- | ---: | ---: | ---: |
| Torch FSDP2＋原生 MoE | 4.7968 | — | 39.85 / 44.35 |
| Torch FSDP2＋MegaMoE | 4.3791 | -8.71% | 38.75 / 44.39 |
| Hyper FSDP＋原生 MoE | 4.8063 | +0.20% | 39.40 / 43.50 |
| Hyper FSDP＋MegaMoE | 4.0359 | -15.86% | 38.68 / 43.68 |

[完整消融结果](#51-完整消融结果)

## 4. 精度对比

**Torch FSDP2＋原生 `fused_npu` 对比 Torch FSDP2＋`fused_hyper_megamoe`，开启确定性与梯度裁剪，各跑 200 步。** 16 个 rank 的逐步输入哈希与学习率一致。

![200 步精度对比，rank 0 的 loss、grad_norm 与差值](assets/megamoe_precision_rank0.png)

第 200 步，rank 0 的 loss 收敛到 **9.48×10⁻⁹（原生 MoE）** 和 **2.56×10⁻⁸（MegaMoE）**，grad_norm 降至 **3.20×10⁻⁶** 和 **5.62×10⁻⁶**。

## 5. 附录

### 5.1 完整消融结果

每组复测 3 次，每次 50 步，关闭 profiling。单轮步时为 rank 0 第 23–50 步平均耗时 `(T50 − T22) / 28`，T 取 CSV 的 `elapsed_seconds`。汇总取三轮均值，峰值显存取全部记录的最大值。各组输入 token 哈希和学习率一致，部分配置来自不同批次。

| 方案 | ViT 通信融合 | 平均步时（s） | 对照基线 | 步时变化 | 峰值 allocated / reserved（GiB） |
| --- | --- | ---: | --- | ---: | ---: |
| Torch FSDP2＋原生 MoE | — | 4.7968 | — | — | 39.85 / 44.35 |
| Torch FSDP2＋MegaMoE | — | 4.3791 | Torch 原生 MoE | -8.71% | 38.75 / 44.39 |
| Hyper FSDP＋原生 MoE | 关 | 5.0424 | Torch 原生 MoE | +5.12% | 39.40 / 43.71 |
| Hyper FSDP＋原生 MoE | 开 | 4.8947 | Hyper 原生 MoE，ViT 融合关 | -2.93% | 39.44 / 43.71 |
| Hyper FSDP＋原生 MoE＋Expert FSDP `Shard(0)` | 开 | 4.8063 | Hyper 原生 MoE，ViT 融合开 | -1.81% | 39.40 / 43.50 |
| Hyper FSDP＋MegaMoE | 关 | 4.3855 | Hyper 原生 MoE，ViT 融合关 | -13.03% | 39.04 / 44.00 |
| Hyper FSDP＋MegaMoE | 开 | 4.2409 | Hyper MegaMoE，ViT 融合关 | -3.30% | 39.04 / 43.85 |
| Hyper FSDP＋MegaMoE＋Expert FSDP `Shard(0)` | 开 | 4.0359 | Hyper MegaMoE，ViT 融合开 | -4.83% | 38.68 / 43.68 |

### 5.2 Profiling 与配置建议

单独采集 rank 0 第 20–21 步的 CPU/NPU 时间线。

| 对照 | 采样结果 |
| --- | --- |
| Hyper＋MegaMoE，开启 ViT 通信融合 | 视觉塔 AllGather **1,323 → 111 次/步**，ReduceScatter **333 → 28 次/步**。全步未掩盖 HCCL 平均 **527 → 261 ms**。 |
| Hyper FSDP＋原生 MoE＋Expert FSDP `Shard(0)` | 专家 FSDP 钩子中的 `aten::cat` **240 → 0 次/步**。AllGather 和 ReduceScatter 次数一致。 |

Hyper FSDP＋EP 的多模态训练中，如果视觉塔有大量小粒度 AllGather 和 ReduceScatter，可优先试 `comm_fusion_vit=true`，同时保持全局 `comm_fusion=false`。如果 EP 本地专家数能被 expert FSDP 组大小整除，且专家权重布局支持沿第 0 维切分，可以叠加 `expert_fsdp_shard_dim=0`，省去 AllGather 后的权重重排和 ReduceScatter 前的梯度重排。本次 Qwen3.5 8K、EP=4 实验中，两项同时开启时平均步时最短。

### 5.3 复现配置

| 项目 | 设置 |
| --- | --- |
| 批量 | Micro batch size=1，梯度累加=1，replicate=1 |
| 优化器 | AdamW，学习率 1e-5，cosine 调度，最大梯度范数 1.0 |
| 混合精度 | BF16 参数，FP32 归约 |
| 软件 | Torch 2.10.0，torch_npu 2.10.0.post2，CANN 9.2，匹配的 HyperMulticore 预编译包 |
