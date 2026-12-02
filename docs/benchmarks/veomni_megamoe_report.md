# VeOmni＋Hyper MegaMoE 实验报告

## 1. 核心结论

- **性能**：开启 MegaMoE 后，Torch FSDP2 和 Hyper FSDP 的中位步时分别下降 **9.77%** 和 **14.67%**。Hyper FSDP＋MegaMoE 再切换到专家权重 `Shard(0)` 后，步时从 **4.1510 s 降至 4.0382 s**。
- **精度**：Torch FSDP2 下，两组均完成 200 步。第 200 步 rank 0 的 loss 和 grad_norm 差值分别为 **+1.61×10⁻⁸** 和 **+2.42×10⁻⁶**。全程差异见精度图。

## 2. 性能和显存

**Qwen3.5-35B-A3B，单机 16 卡，8K tokens/rank，SP=1、EP=4，FSDP shard=16、expert FSDP shard=4，GBS=16。**

各组使用完整预训练权重、平衡合成多模态数据、AdamW 和非重入完全重算。Hyper 组前向和反向预取深度均为 1，`comm_fusion=false`、`comm_fusion_vit=true`。

### 2.1 MegaMoE 消融

| 方案 | 中位步时（s） | 开启 MegaMoE 后步时下降 | 峰值 allocated / reserved（GiB） |
| --- | ---: | ---: | ---: |
| Torch FSDP2＋原生 MoE | 4.7965 | — | 39.85 / 44.35 |
| Torch FSDP2＋MegaMoE | 4.3278 | **9.77%** | 38.75 / 44.39 |
| Hyper FSDP＋原生 MoE | 4.8648 | — | 39.44 / 43.71 |
| Hyper FSDP＋MegaMoE | 4.1510 | **14.67%** | 39.04 / 43.85 |

四组使用相同的专家权重分片配置。与 Torch FSDP2 相比，Hyper FSDP 在原生 MoE 下步时高 1.42%，在 MegaMoE 下步时低 4.09%。

### 2.2 Expert FSDP 沿第 0 维切分

| Hyper FSDP 方案 | 原配置步时（s） | `Shard(0)` 步时（s） | 步时下降 | `Shard(0)` 峰值 allocated / reserved（GiB） |
| --- | ---: | ---: | ---: | ---: |
| 原生 MoE | 4.8648 | 4.7159 | 3.06% | 39.40 / 43.50 |
| MegaMoE | 4.1510 | **4.0382** | **2.72%** | 38.68 / 43.68 |

MegaMoE 的 `Shard(0)` 三轮均快于原配置的最快一轮，中位步时较 Torch FSDP2＋MegaMoE 低 **6.69%**。原生 MoE 的 `Shard(0)` 有两轮更快，第一轮更慢。

### 2.3 Profiling 分析

单独采集 rank 0 第 20–21 步的 CPU/NPU 时间线。

| 对照 | 采样结果 |
| --- | --- |
| Hyper＋MegaMoE，开启 ViT 通信融合 | 视觉塔 AllGather **1,323 → 111 次/步**，ReduceScatter **333 → 28 次/步**。全步未掩盖 HCCL 平均 **527 → 261 ms**。 |
| Hyper＋原生 MoE，专家权重改为 `Shard(0)` | 专家 FSDP 钩子中的 `aten::cat` **240 → 0 次/步**。AllGather 和 ReduceScatter 次数一致。 |

`Shard(0)` 下，AllGather 按 rank 收到的专家权重已经是最终布局，省去复制重排；反向也省去 ReduceScatter 前的梯度重排。

原生 MoE 的预取对照中，两版均开启 ViT 融合。将反向预取移到专家模块后，步时从旧版单轮的 4.8035 s 到新版三轮中位的 4.8648 s，采样中反向 16-rank AllGather 的未掩盖时间也从 84–86 ms 增至 235–245 ms。 [反向预取实现](https://github.com/mindspore-ai/hyper-parallel/pull/1796)

## 3. 精度对比

**Torch FSDP2＋原生 `fused_npu` 对比 Torch FSDP2＋`fused_hyper_megamoe`，开启确定性与梯度裁剪，各跑 200 步。** 16 个 rank 的逐步输入哈希与学习率一致。

![200 步精度对比，rank 0 的 loss、grad_norm 与差值](assets/megamoe_precision_rank0.png)

差值为 MegaMoE 减原生 MoE。跨全部 rank 和步数的最大绝对差为 loss **9.23×10⁻³**、grad_norm **2.52**。

## 4. 使用方式

在 VeOmni 中设置 `model.ops_implementation.moe_implementation: fused_hyper_megamoe`。支持 BF16、合并 gate/up 权重的 SwiGLU 专家，可搭配 Torch FSDP2 或 Hyper FSDP。安装与 Torch、torch_npu、Python ABI 和 CANN 匹配的 HyperMulticore 包。 [HyperMulticore MegaMoE](https://github.com/mindspore-ai/hyper-multicore/blob/master/docs/mega_moe.md)

## 5. 附录

### 5.1 三轮步时

每轮 50 步，关闭 profiling。以第 11–50 步最慢 rank 的逐步耗时取中位数，再取三轮中位数。峰值显存取全部记录中的最大值。各组输入 token 哈希和学习率一致，部分 Torch 与 Hyper 组来自不同批次。

| 方案 | 第 1 轮（s） | 第 2 轮（s） | 第 3 轮（s） |
| --- | ---: | ---: | ---: |
| Torch FSDP2＋原生 MoE | 4.7946 | 4.7965 | 4.8174 |
| Torch FSDP2＋MegaMoE | 4.3149 | 4.3822 | 4.3278 |
| Hyper FSDP＋原生 MoE | 4.8648 | 4.8585 | 4.8777 |
| Hyper FSDP＋MegaMoE | 4.2187 | 4.1040 | 4.1510 |
| Hyper FSDP＋原生 MoE（`Shard(0)`） | 4.9891 | 4.7159 | 4.6779 |
| Hyper FSDP＋MegaMoE（`Shard(0)`） | 4.0311 | 4.0456 | 4.0382 |

### 5.2 复现配置

| 项目 | 设置 |
| --- | --- |
| 批量 | Micro batch size=1，梯度累加=1，replicate=1 |
| 优化器 | AdamW，学习率 1e-5，cosine 调度，最大梯度范数 1.0 |
| 混合精度 | BF16 参数，FP32 归约 |
| 软件 | Torch 2.10.0，torch_npu 2.10.0.post2，CANN 9.2，匹配的 HyperMulticore 预编译包 |
| 代码 | VeOmni `4d09d107`，Hyper 基于 `9c9d83f6` 加专家反向预取修改 |
