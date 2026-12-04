# VeOmni＋Hyper MegaMoE 实验报告

## 1. 核心结论

- **性能**：固定分片与通信融合配置，开启 MegaMoE 后，Torch FSDP2 和 Hyper FSDP 的平均步时分别缩短 **10.81%** 和 **12.23%**。
- **精度**：Torch FSDP2 和 Hyper FSDP 的 200 步确定性对照中，MegaMoE 与原生 MoE 的收敛趋势一致。

## 2. 使用方式

**安装算子包**

使用 `hyper-multicore` 的预编译 wheel，MegaMoE 启动时无需现场编译。本次实测中，原生 MoE 和 MegaMoE 从启动命令到进入训练循环的耗时接近。 [HyperMulticore 构建与安装指南](https://github.com/mindspore-ai/hyper-multicore/blob/master/docs/build.md)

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

各组使用完整预训练权重、平衡合成多模态数据、AdamW 和非重入完全重算，均设置 `expert_fsdp_shard_dim: 0`。Hyper FSDP 的前后向预取深度均为 1，`comm_fusion=false`、`comm_fusion_vit=true`。原生 MoE 两组采用同批三轮复测结果。

| 方案 | 平均步时（s） | 步时变化（较 Torch FSDP2＋原生 MoE） | 峰值 allocated / reserved（GiB） |
| --- | ---: | ---: | ---: |
| Torch FSDP2＋原生 MoE | 4.6990 | — | 39.87 / 44.51 |
| Torch FSDP2＋MegaMoE | 4.1911 | -10.81% | 38.75 / 44.58 |
| Hyper FSDP＋原生 MoE | 4.5985 | -2.14% | 39.43 / 43.58 |
| Hyper FSDP＋MegaMoE | 4.0359 | -14.11% | 38.68 / 43.68 |

[完整消融结果](#51-完整消融结果)

## 4. 精度对比

### 4.1 Torch FSDP2

**Torch FSDP2＋原生 `fused_npu` 对比 Torch FSDP2＋`fused_hyper_megamoe`，开启确定性与梯度裁剪，各跑 200 步。** 16 个 rank 的逐步输入哈希与学习率一致。

![200 步精度对比，rank 0 的 loss、grad_norm 与差值](assets/megamoe_precision_rank0.png)

### 4.2 Hyper FSDP

**Hyper FSDP＋原生 `fused_npu` 对比 Hyper FSDP＋`fused_hyper_megamoe`，开启确定性与梯度裁剪，各跑 200 步。** 16 个 rank 的逐步输入哈希与学习率一致。

![Hyper FSDP 200 步精度对比，rank 0 的 loss、grad_norm 与差值](assets/megamoe_hyper_fsdp_precision_rank0.png)

### 4.3 专家前反向逐位对照

在 4 卡、EP=4、每 rank 128 token 的 Qwen3.5 专家级测试中，固定输入、专家权重、路由索引和上游梯度。VeOmni 沿用原生 EP 派发和专家计算，用 CANN `permute` 核对映射后，使用 `unpermute` 和 FP32 路由权重合并专家输出。

图中每项取 4 个 rank 相对 MegaMoE 的最大绝对差。随机路由权重和全 1 路由权重下，使用 CANN 合并后，前向输出和四项梯度均逐位一致。

![专家前反向最大绝对差，VeOmni 原生路径和 CANN 合并路径分别与 MegaMoE 对比](assets/megamoe_expert_cann_combine_precision.png)

## 5. 附录

### 5.1 完整消融结果

每组复测 3 次，每次 50 步，关闭 profiling。单轮步时为 rank 0 第 23–50 步平均耗时 `(T50 − T22) / 28`，T 取 CSV 的 `elapsed_seconds`。汇总取三轮均值，峰值显存为全部记录的最大 allocated / reserved。各组输入 token 哈希和学习率一致。未显式设置时，专家 FSDP 使用默认的 `Shard(1)`。

| FSDP 配置 | 原生 MoE 步时（s） | MegaMoE 步时（s） | 开启 MegaMoE 后步时下降 | 原生 MoE 峰值显存（GiB） | MegaMoE 峰值显存（GiB） |
| --- | ---: | ---: | ---: | ---: | ---: |
| Torch FSDP2 | 4.9486 | 4.3791 | 11.51% | 39.83 / 44.27 | 38.75 / 44.39 |
| Torch FSDP2＋Expert FSDP `Shard(0)` | 4.6990 | 4.1911 | 10.81% | 39.87 / 44.51 | 38.75 / 44.58 |
| Hyper FSDP | 5.0424 | 4.3855 | 13.03% | 39.40 / 43.71 | 39.04 / 44.00 |
| Hyper FSDP＋ViT 通信融合 | 4.9647 | 4.2409 | 14.58% | 39.43 / 44.01 | 39.04 / 43.85 |
| Hyper FSDP＋ViT 通信融合＋Expert FSDP `Shard(0)` | 4.5985 | 4.0359 | 12.23% | 39.43 / 43.58 | 38.68 / 43.68 |

### 5.2 配置建议

根据本次 Profiling，Hyper FSDP＋EP 的多模态训练可按以下条件配置。

- 视觉塔有大量小粒度 AllGather 和 ReduceScatter 时，可设 `comm_fusion_vit=true`，同时保持全局 `comm_fusion=false`。
- EP 本地专家数能被 expert FSDP 组大小整除、且权重布局支持沿第 0 维切分时，可设 `expert_fsdp_shard_dim=0`，省去专家权重和梯度的重排。

### 5.3 复现配置

| 项目 | 设置 |
| --- | --- |
| 批量 | Micro batch size=1，梯度累加=1，replicate=1 |
| 优化器 | AdamW，学习率 1e-5，cosine 调度，最大梯度范数 1.0 |
| 混合精度 | BF16 参数，FP32 归约 |
| 软件 | Torch 2.10.0，torch_npu 2.10.0.post2，CANN 9.2，匹配的 HyperMulticore 预编译包 |
