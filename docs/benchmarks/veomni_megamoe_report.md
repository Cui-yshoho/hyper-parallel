# VeOmni＋Hyper MegaMoE 实验报告

## 1. 核心结论

- **性能**：已完成的配置中，Torch FSDP2＋MegaMoE 和 Hyper FSDP＋MegaMoE 的最佳中位步时分别为 **4.3278 s** 和 **4.0382 s**。
- **精度**：Torch FSDP2 下，两组均完成 200 步。第 200 步 rank 0 的 loss 和 grad_norm 差值分别为 **+1.61×10⁻⁸** 和 **+2.42×10⁻⁶**。

## 2. 使用方式

在 VeOmni 中设置 `model.ops_implementation.moe_implementation: fused_hyper_megamoe`。支持 BF16、合并 gate/up 权重的 SwiGLU 专家，可搭配 Torch FSDP2 或 Hyper FSDP。安装与 Torch、torch_npu、Python ABI 和 CANN 匹配的 HyperMulticore 包。 [HyperMulticore MegaMoE](https://github.com/mindspore-ai/hyper-multicore/blob/master/docs/mega_moe.md)

## 3. 性能和显存

**Qwen3.5-35B-A3B，单机 16 卡，8K tokens/rank，SP=1、EP=4，FSDP shard=16、expert FSDP shard=4，GBS=16。**

各组使用完整预训练权重、平衡合成多模态数据、AdamW 和非重入完全重算。Hyper 组前向和反向预取深度均为 1，全局 `comm_fusion=false`。

| 方案 | ViT 通信融合 | 中位步时（s） | 峰值 allocated / reserved（GiB） |
| --- | --- | ---: | ---: |
| Torch FSDP2＋原生 MoE | — | 4.7965 | 39.85 / 44.35 |
| Torch FSDP2＋MegaMoE | — | 4.3278 | 38.75 / 44.39 |
| Hyper FSDP＋原生 MoE＋Expert FSDP `Shard(0)` | 开 | 4.7159 | 39.40 / 43.50 |
| Hyper FSDP＋MegaMoE＋Expert FSDP `Shard(0)` | 开 | **4.0382** | 38.68 / 43.68 |

每种 FSDP 与 MoE 组合均选取已完成复测的最短中位步时。 [完整消融结果](#51-完整消融结果)

## 4. 精度对比

**Torch FSDP2＋原生 `fused_npu` 对比 Torch FSDP2＋`fused_hyper_megamoe`，开启确定性与梯度裁剪，各跑 200 步。** 16 个 rank 的逐步输入哈希与学习率一致。

![200 步精度对比，rank 0 的 loss、grad_norm 与差值](assets/megamoe_precision_rank0.png)

差值为 MegaMoE 减原生 MoE。跨全部 rank 和步数的最大绝对差为 loss **9.23×10⁻³**、grad_norm **2.52**。

## 5. 附录

### 5.1 完整消融结果

每组复测 3 次，每次 50 步，关闭 profiling。每次取第 11–50 步最慢 rank 的逐步耗时中位数，汇总步时取三轮中位数，逐轮表另列这三个值的算术平均。峰值显存取全部记录中的最大值。各组输入 token 哈希和学习率一致，部分 Torch 与 Hyper 组来自不同批次。

| 方案 | ViT 通信融合 | 中位步时（s） | 峰值 allocated / reserved（GiB） |
| --- | --- | ---: | ---: |
| Torch FSDP2＋原生 MoE | — | 4.7965 | 39.85 / 44.35 |
| Torch FSDP2＋MegaMoE | — | 4.3278 | 38.75 / 44.39 |
| Hyper FSDP＋原生 MoE | 关 | 4.9949 | 39.40 / 43.71 |
| Hyper FSDP＋原生 MoE | 开 | 4.8648 | 39.44 / 43.71 |
| Hyper FSDP＋原生 MoE＋Expert FSDP `Shard(0)` | 开 | 4.7159 | 39.40 / 43.50 |
| Hyper FSDP＋MegaMoE | 关 | 4.3872 | 39.04 / 44.00 |
| Hyper FSDP＋MegaMoE | 开 | 4.1510 | 39.04 / 43.85 |
| Hyper FSDP＋MegaMoE＋Expert FSDP `Shard(0)` | 开 | **4.0382** | 38.68 / 43.68 |

- **ViT 通信融合**：Hyper FSDP 下，原生 MoE 和 MegaMoE 的中位步时分别下降 **2.60%** 和 **5.38%**。
- **Expert FSDP `Shard(0)`**：固定 Hyper FSDP 并开启 ViT 通信融合，原生 MoE 和 MegaMoE 的中位步时分别下降 **3.06%** 和 **2.72%**。

| 方案 | ViT 通信融合 | 第 1 轮中位步时（s） | 第 2 轮中位步时（s） | 第 3 轮中位步时（s） | 三轮均值（s） |
| --- | --- | ---: | ---: | ---: | ---: |
| Torch FSDP2＋原生 MoE | — | 4.7946 | 4.7965 | 4.8174 | 4.8028 |
| Torch FSDP2＋MegaMoE | — | 4.3149 | 4.3822 | 4.3278 | 4.3416 |
| Hyper FSDP＋原生 MoE | 关 | 4.9949 | 5.0251 | 4.9678 | 4.9959 |
| Hyper FSDP＋原生 MoE | 开 | 4.8648 | 4.8585 | 4.8777 | 4.8670 |
| Hyper FSDP＋原生 MoE＋Expert FSDP `Shard(0)` | 开 | 4.9891 | 4.7159 | 4.6779 | 4.7943 |
| Hyper FSDP＋MegaMoE | 关 | 4.3817 | 4.3872 | 4.3967 | 4.3885 |
| Hyper FSDP＋MegaMoE | 开 | 4.2187 | 4.1040 | 4.1510 | 4.1579 |
| Hyper FSDP＋MegaMoE＋Expert FSDP `Shard(0)` | 开 | 4.0311 | 4.0456 | 4.0382 | 4.0383 |

### 5.2 Profiling 与配置建议

单独采集 rank 0 第 20–21 步的 CPU/NPU 时间线。

| 对照 | 采样结果 |
| --- | --- |
| Hyper＋MegaMoE，开启 ViT 通信融合 | 视觉塔 AllGather **1,323 → 111 次/步**，ReduceScatter **333 → 28 次/步**。全步未掩盖 HCCL 平均 **527 → 261 ms**。 |
| Hyper FSDP＋原生 MoE＋Expert FSDP `Shard(0)` | 专家 FSDP 钩子中的 `aten::cat` **240 → 0 次/步**。AllGather 和 ReduceScatter 次数一致。 |

Hyper FSDP＋EP 的多模态训练中，如果视觉塔有大量小粒度 AllGather 和 ReduceScatter，可优先试 `comm_fusion_vit=true`，同时保持全局 `comm_fusion=false`。如果 EP 本地专家数能被 expert FSDP 组大小整除，且专家权重布局支持沿第 0 维切分，可以叠加 `expert_fsdp_shard_dim=0`，省去 AllGather 后的权重重排和 ReduceScatter 前的梯度重排。本次 Qwen3.5 8K、EP=4 实验中，两项同时开启时中位步时最短。

### 5.3 复现配置

| 项目 | 设置 |
| --- | --- |
| 批量 | Micro batch size=1，梯度累加=1，replicate=1 |
| 优化器 | AdamW，学习率 1e-5，cosine 调度，最大梯度范数 1.0 |
| 混合精度 | BF16 参数，FP32 归约 |
| 软件 | Torch 2.10.0，torch_npu 2.10.0.post2，CANN 9.2，匹配的 HyperMulticore 预编译包 |
