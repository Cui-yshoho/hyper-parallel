# VeOmni + HyperMulticore MegaKernel 实验报告

## 1. 算子支持概览

VeOmni 在 Ascend A3 上通过 HyperMulticore 0.5.0 支持三类融合算子和两项 MegaMoE 扩展。

| 算子或扩展 | 功能 | 适用场景 |
| --- | --- | --- |
| MegaMoE | 融合 token 分发、专家计算和结果汇合 | MoE 模型的专家并行训练 |
| MegaGate | 融合路由评分、Top-K 选择和权重归一化 | DeepSeek-V4.1 纯文本和图文混合训练 |
| MegaMHC | 融合 Attention 输出到 FFN 输入之间的残差更新、归一化和多路残差聚合 | DeepSeek-V4.1 四路残差训练 |
| MegaMoE 扩展 · Clamped SwiGLU | 按模型设定的阈值裁剪 Gate 和 Up 分支的激活值 | DeepSeek-V4.1 等采用 Clamped SwiGLU 的模型 |
| MegaMoE 扩展 · HotReplica | 复制热点专家，由其他 EP rank 分担计算 | 专家请求持续集中在少数 EP rank 的训练 |

## 2. 核心结论

| 训练场景 | 建议配置 | 实测结果 |
| --- | --- | --- |
| DeepSeek-V4.1 使用 Clamped SwiGLU | 启用 MegaMoE | 专家前反向耗时缩短 **19.57%** |
| DeepSeek-V4.1 纯文本或图文混合训练 | 启用 MegaGate | 纯文本和图文混合路由耗时分别缩短 **8.23%** 和 **9.70%** |
| DeepSeek-V4.1 使用四路残差和 20 轮 Sinkhorn | 启用 MegaMHC | Attention 输出到 FFN 输入的前反向耗时较 CANN 缩短 **66.76%** |
| Qwen3.5-35B-A3B 专家负载持续不均 | 对比 HotReplica 开关前后的整模步时和峰值显存 | 受控偏载下，最忙 rank 的负载从组内平均值的 **4 倍** 降至约 **1.005 倍**。Torch FSDP2 步时缩短 **1.57%**，Hyper FSDP 步时基本持平 |

**训练精度**　DeepSeek-V4.1 两层小模型和 Qwen3.5-35B-A3B 整模均完成 200 步对照训练，各组 Loss 下降趋势一致。Qwen3.5-35B-A3B 开启 HotReplica 后每步均触发专家复制，部分步骤的 Grad Norm 差异较大。

## 3. 启用方式

在 VeOmni Ascend 环境中安装 HyperMulticore。PyTorch 2.10.0 搭配 `torch-npu==2.10.0.post7`。

```bash
source /path/to/cann/set_env.sh
python -m pip install hyper-multicore==0.5.0
source "$(command -v hyper_multicore_set_env.bash)"
```

### 3.1 DeepSeek-V4.1

在 SeedOmni 的 LLM 模块中配置专家计算、路由和 mHC 融合。以下配置适用于 BF16、EP > 1 的训练。

```yaml
ops_implementation:
  moe_implementation: fused_hyper_megamoe
  moe_router_implementation: fused_hyper_megagate
  mhc_implementation: fused_hyper_megamhc
  rms_norm_implementation: torch_npu
```

| 算子 | 启用条件 | 配置说明 |
| --- | --- | --- |
| MegaMoE | Gate 和 Up 权重合并存储 | DeepSeek-V4.1 默认设置 `"swiglu_limit": 10.0`，选择 `fused_hyper_megamoe` 即可自动启用 Clamped SwiGLU |
| MegaGate | 评分函数为 `sqrtsoftplus`，Top-K 大于 1 时归一化权重 | 文本和图像可使用不同的路由偏置 |
| MegaMHC | `hc_mult=4`、`hc_sinkhorn_iters=20`，已安装 `cann_ops_transformer` | 融合范围外的 mHC 操作使用 CANN，RMSNorm 由 `rms_norm_implementation` 控制。关闭融合时设置 `mhc_implementation: cann` |

### 3.2 Qwen3.5-35B-A3B

**负载相对均衡时，使用 MegaMoE。**

```yaml
model:
  ops_implementation:
    moe_implementation: fused_hyper_megamoe
```

**负载持续不均时，可启用 HotReplica。** 规划器评估复制成本后，仅在预计能缩短计算时间时创建副本。

```yaml
model:
  ops_implementation:
    moe_implementation: fused_hyper_megamoe_hot_replica
```

两种配置均要求 EP > 1，默认使用 Push 模式，分发和汇合均按 128 行分块。本次测试关闭了 VeOmni 独立的 EP 负载均衡器。

## 4. 实验配置

实验在单机 Ascend A3 上进行，使用 CANN 9.2.0、PyTorch 2.10.0、torch-npu 2.10.0.post7、HyperMulticore 0.5.0 和 Transformers 5.27.0。

### 4.1 DeepSeek-V4.1

| 模型参数 | 算子基准 | 两层小模型 |
| --- | ---: | ---: |
| `hidden_size` | 5120 | 512 |
| `moe_intermediate_size` | 2304 | 128 |
| `n_routed_experts` | 384 | 16 |
| `num_experts_per_tok` | 6 | 2 |
| `swiglu_limit` | 10 | 1 |
| `hc_mult` | 4 | 4 |
| `hc_sinkhorn_iters` | 20 | 20 |

| 测试项 | 并行配置 | 每个 rank 的输入 |
| --- | --- | --- |
| MegaMoE + Clamped SwiGLU | EP=4 | 8,192 tokens |
| MegaGate | 单卡 | 8,192 tokens，纯文本组无视觉位置，图文混合组每 3 个位置中有 1 个视觉位置 |
| MegaMHC | 单卡 | 8,192 tokens |
| 两层小模型前反向 | EP=2 | 256 tokens |
| 两层小模型训练 | EP=4 | 每步 256 个字节，共 200 步 |

小模型使用不同分片的对话文本进行训练和验证，按 UTF-8 编码预测下一字节。两组使用相同的随机初始权重和输入，采用 BF16 计算、FP32 主权重和 AdamW，学习率为 3e-4。训练前及之后每 20 步在固定的 8,192 个目标字节上计算验证集 Loss。

### 4.2 Qwen3.5-35B-A3B

| 项目 | 设置 |
| --- | --- |
| 并行策略 | 16 个 rank，Torch FSDP2 或 Hyper FSDP，EP=4，`expert_fsdp_shard_dim=1` |
| 训练配置 | BF16，序列长度 8,192，全局批量 16，微批量 1，AdamW，峰值学习率 1e-5 |
| 数据 | LLaVA 中英图文、LLaVA-Video 视频与 Tulu-3 SFT 对话 |
| 受控偏载 | 每层有 256 个专家。测试脚本将全部 40 层的候选范围限制为 EP 组首个 rank 的 64 个专家（编号 0–63）。路由器仍参与训练并动态选择 Top-8 |
| 性能测试 | 每组 320 条序列，训练 20 步，前 10 步预热 |
| 精度测试 | Hyper FSDP，每组 3,200 条序列，训练 200 步，随机种子 42 |

两组使用相同的预训练权重、样本和路由限制，均启用 MegaMoE，仅切换 HotReplica 开关。精度测试额外启用 `train.enable_full_determinism=true`，并设置以下环境变量。

```bash
export HCCL_DETERMINISTIC=strict
export NPU_DETERMINISTIC=1
```

## 5. 性能

### 5.1 DeepSeek-V4.1 算子与模块

下表分别统计各模块的前反向耗时，各项降幅不能直接相加估算整模收益。

| 场景 | 对照实现 | 对照耗时（ms） | 融合耗时（ms） | 耗时缩短 |
| --- | --- | ---: | ---: | ---: |
| MegaMoE + Clamped SwiGLU | `fused_npu` | 75.6346 | 60.8344 | 19.57% |
| MegaGate 纯文本 | `eager` | 2.1446 | 1.9680 | 8.23% |
| MegaGate 图文混合 | `eager` | 2.1665 | 1.9564 | 9.70% |
| MegaMHC | `cann` | 37.3421 | 12.4139 | 66.76% |
| MegaMHC | `eager` | 41.0016 | 12.5529 | 69.38% |

MegaMoE 与 `fused_npu` 均设置 `swiglu_limit=10.0`，比较的是相同裁剪条件下的专家前反向耗时。

对照组和融合组使用相同的输入、参数和上游梯度，预热后交替运行六轮，取各轮平均耗时的中位数。路由和 mHC 每轮执行 10 次，专家每轮执行 5 次，专家耗时取最慢的 rank。

### 5.2 Qwen3.5-35B-A3B 整模与 HotReplica 算子

**专家负载分布**　关闭 HotReplica 时，每个 EP 组的 262,144 个专家请求全部由一个 rank 处理。开启后，另外三个 rank 通过热点专家副本分担计算。两种并行策略下，最忙 rank 的平均接收量均只比组内均值高约 **0.5%**。

负载不均衡系数 = 最忙 rank 接收的专家请求数 ÷ EP 组内各 rank 的平均接收量。系数越接近 1，负载越均衡。

| 并行策略 | 关闭时的平均系数 | 开启时的平均系数 | 开启时的最大系数 |
| --- | ---: | ---: | ---: |
| Torch FSDP2 | 4.0000 | 1.0047 | 1.0314 |
| Hyper FSDP | 4.0000 | 1.0048 | 1.0358 |

每个 token 按 Top-8 计为 8 个专家请求，组内平均每个 rank 接收 65,536 个请求。负载单独采集，按步、层和 EP 组分别计算系数。每种配置共 20 步 × 40 层 × 4 个 EP 组，即 3,200 个观测值，不计填充和反向重计算。

**整模训练**　开启 HotReplica 后，Torch FSDP2 和 Hyper FSDP 的峰值显存分别降低 1.77 GiB 和 1.81 GiB。

| 并行策略 | 关闭 HotReplica（秒/步） | 开启 HotReplica（秒/步） | 步时缩短 | 峰值显存变化（GiB） |
| --- | ---: | ---: | ---: | ---: |
| Torch FSDP2 | 4.5829 | 4.5109 | 1.57% | 40.20 → 38.43 |
| Hyper FSDP | 4.4635 | 4.4595 | 0.09% | 40.61 → 38.80 |

每步取最慢 rank 的耗时，再对第 11–20 步求均值。峰值显存取所有 rank 的最大分配量。两种并行策略下，开启 HotReplica 后每个 rank 均记录到 1,600 次带副本的前向执行，包含梯度检查点重计算。

**专家算子**　EP=4 时，全部请求集中在一个 rank 的 64 个专家上。HotReplica 在 35 次调用中均触发复制，专家前反向耗时从 28.83 ms 降至 22.50 ms，缩短 **21.97%**。该降幅仅适用于专家算子。

算子配置为 `hidden_size=2048`、`moe_intermediate_size=512`、`num_experts=256`、`top_k=8`。

## 6. 精度

### 6.1 DeepSeek-V4.1 小模型训练

第 200 步，原生实现的验证集 Loss 为 2.827，启用 MegaMoE、MegaGate 和 MegaMHC 后为 2.860。

图中上排为每步的训练 Loss 和 Grad Norm，下排为原生实现与融合实现对应指标的绝对差。

![两层小模型的训练 Loss、Grad Norm 及逐步绝对差](assets/megakernels/toy/toy.png)

### 6.2 DeepSeek-V4.1 路由与梯度

在 EP=2 的两层模型上，原生实现与融合实现使用相同的权重和输入。启用 MegaMoE、MegaGate、MegaMHC 和 HotReplica 后，**1,024 次 Top-K 路由选择的专家集合全部一致**。

| 对比指标 | 输出 | 输入梯度 | 参数梯度 |
| --- | ---: | ---: | ---: |
| 相对 L2 误差 | 0.078% | 0.334% | 0.745% |

各项误差取两个 rank 中的较大值。参数梯度按每个 rank 的 50 个参数拼接后计算。

### 6.3 Qwen3.5-35B-A3B 整模训练

Hyper FSDP 下，200 步共 3,200 对输入和学习率全部匹配。开启 HotReplica 后，每个 rank 均记录到 16,000 次带副本的前向执行，覆盖全部 200 步。

关闭和开启 HotReplica 时，最后 20 步的平均 Loss 分别为 **0.92362** 和 **0.92367**。两组从第 2 步开始出现数值差异。第 187 步的 Grad Norm 差异最大，关闭时为 1.1182，开启时为 0.7713。

![Qwen3.5-35B-A3B 受控偏载下的 200 步 Loss、Grad Norm 及逐步最大绝对差](assets/megakernels/results/precision.png)

图中上排为每步 16 个 rank 的均值，下排为每步各 rank 的最大绝对差。200 步内，Loss 和 Grad Norm 的最大绝对差分别为 0.01109 和 0.34694。

### 6.4 算子前反向精度

下表对比相同输入、权重和上游梯度下的计算结果，误差均为相对 L2 误差。

| 算子 | 对照实现 | 输出 | 梯度 |
| --- | --- | --- | --- |
| MegaMoE + Clamped SwiGLU | `fused_npu` | 一致 | 输入误差 0.0182%，Gate/Up 权重误差 0.0066%，路由权重和 Down 权重误差均为 0 |
| MegaGate | `eager` | 纯文本和图文路由的专家集合、对应权重及 logits 均一致 | 输入和投影权重误差均为 0 |
| MegaMHC | `cann` | 5 个输出的最大误差为 0.028% | 9 类梯度的最大误差为 0.325% |
| HotReplica 受控偏载 | MegaMoE | 一致 | 输入和路由权重误差均为 0，Gate/Up 和 Down 权重误差均约为 0.061% |

## 7. 附录

- [VeOmni 接入代码](https://github.com/Cui-yshoho/VeOmni/tree/eb6abe706246b6a7ee61a4c222a098709d5e387a)
- 实验复现说明 · [算子与整模训练](assets/megakernels/benchmark/README.md) · [DeepSeek-V4.1 小模型](assets/megakernels/toy/README.md)
- [算子性能与精度原始数据](assets/megakernels/results)
- DeepSeek-V4.1 小模型训练精度（CSV） · [原生实现](assets/megakernels/toy/native.csv) · [融合实现](assets/megakernels/toy/fused.csv)
- Qwen3.5-35B-A3B 受控偏载整模训练（CSV） · [Torch FSDP2 性能](assets/megakernels/results/perf/fsdp2/steps.csv) · [Hyper FSDP 性能](assets/megakernels/results/perf/hyper_fsdp2/steps.csv) · [200 步精度](assets/megakernels/results/precision/hyper_fsdp2/steps.csv)
- Qwen3.5-35B-A3B 专家负载统计（CSV） · [汇总数据](assets/megakernels/results/load/load_summary.csv) · [逐步逐层接收量](assets/megakernels/results/load/load_by_layer.csv)
