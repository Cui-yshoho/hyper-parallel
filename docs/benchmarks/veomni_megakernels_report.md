# VeOmni + HyperMulticore MegaKernel 实验报告

## 1. 算子支持概览

VeOmni 基于 HyperMulticore 0.5.0，在 Ascend A3 上接入了 **MegaMoE、MegaGate 和 MegaMHC** 三类融合算子。MegaMoE 还支持 SwiGLU 激活值裁剪和热点专家复制（HotReplica）。

| 算子或扩展能力 | 功能 | 适用场景 |
| --- | --- | --- |
| MegaMoE | 融合 token 分发、专家计算与结果汇合 | MoE 模型的专家并行训练 |
| MegaGate | 融合路由评分、Top-K 专家选择和路由权重归一化 | DeepSeek-V4.1 纯文本及图文混合训练 |
| MegaMHC | 融合从 Attention 输出到 FFN 输入之间的残差更新、归一化和多路残差聚合 | DeepSeek-V4.1 四路残差训练 |
| MegaMoE 的 SwiGLU 裁剪（Clamped SwiGLU） | 在专家计算中保留模型原有的裁剪规则 | DeepSeek-V4.1 默认启用裁剪，选择 MegaMoE 即可沿用 |
| MegaMoE 扩展 · HotReplica | 动态复制热点专家，由其他 EP rank 分担计算 | 专家请求持续集中在少数 EP rank 的训练场景 |

## 2. 核心结论

| 训练场景 | 建议配置 | 选择依据 |
| --- | --- | --- |
| DeepSeek-V4.1 使用带裁剪的 SwiGLU 专家 | 启用 MegaMoE，沿用模型的裁剪上限 | 专家前反向耗时缩短 **19.57%** |
| DeepSeek-V4.1 进行文本或图文混合训练 | 使用 MegaGate 完成 Top-K 路由 | 纯文本和图文路由耗时分别缩短 **8.23%** 和 **9.70%** |
| DeepSeek-V4.1 使用四路残差和 20 轮 Sinkhorn | 启用 MegaMHC | 从 Attention 输出到 FFN 输入的计算耗时较 CANN 缩短 **66.76%** |
| 专家请求持续集中在一个 EP rank | 开启 HotReplica 做整模对照，按步时和显存决定是否保留 | Qwen3.5-35B-A3B 受控偏载下，Torch FSDP2 和 Hyper FSDP 步时分别缩短 **1.57%** 和 **0.09%**，峰值显存分别降低 **1.77 GiB** 和 **1.81 GiB** |

**精度**　DeepSeek-V4.1 两层小模型训练 200 步，原生实现与融合实现的 Loss 下降趋势一致。Qwen3.5-35B-A3B 在受控偏载下训练 200 步，HotReplica 每步均触发专家复制。两组 Loss 下降趋势一致，部分步骤的 Grad Norm 差异较大。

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

| 功能 | 启用条件 | 说明 |
| --- | --- | --- |
| MegaMoE | Gate 和 Up 权重合并存储 | 使用模型传入的 `swiglu_limit` 作为裁剪阈值 |
| MegaGate | 评分函数为 `sqrtsoftplus`，Top-K 大于 1 时归一化权重 | 文本与图像可使用不同的路由偏置 |
| MegaMHC | `hc_mult=4`，`hc_sinkhorn_iters=20` | 融合 Attention 输出到 FFN 输入的计算，其余 mHC 操作自动使用 CANN。关闭融合时改为 `mhc_implementation: cann` |

MegaMHC 依赖 `cann_ops_transformer`。`rms_norm_implementation` 仅控制融合范围外的 RMSNorm。

#### 如何在 MegaMoE 中使用 Clamped SwiGLU

**使用 DeepSeek-V4.1 默认配置时，只需将 `moe_implementation` 设为 `fused_hyper_megamoe`。** 无需修改模型配置，也无需单独启用 MegaGate 或 MegaMHC。

`moe_implementation` 决定由哪个后端执行专家计算，`swiglu_limit` 决定裁剪阈值。VeOmni 的 DeepSeek-V4.1 模型默认将 `swiglu_limit=10.0` 传给路由专家。MegaMoE 在计算 `SiLU(Gate) × Up` 之前，按以下规则裁剪两个分支的值。

| 分支 | 裁剪规则 | 示例 |
| --- | --- | --- |
| Gate | 只限制上界，超过 10 的值取 10 | 12 变为 10，−12 保持不变 |
| Up | 限制在 [−10, 10] 内 | 12 变为 10，−12 变为 −10 |

其他模型需要在代码中读取 `swiglu_limit` 并将其传给专家算子。仅在模型配置文件中添加 `"swiglu_limit": 10.0` 不会自动启用 MegaMoE，也不能让未传递该参数的模型执行裁剪。

### 3.2 Qwen3.5-35B-A3B

对于专家负载相对均衡的训练场景，建议直接使用 MegaMoE。

```yaml
model:
  ops_implementation:
    moe_implementation: fused_hyper_megamoe
```

对于专家负载持续不均衡的训练场景，可启用 HotReplica，通过复制热点专家分摊计算负载。

```yaml
model:
  ops_implementation:
    moe_implementation: fused_hyper_megamoe_hot_replica
```

启用 HotReplica 后，系统会评估复制成本，只有预计能缩短计算时间时才会创建副本。

两种配置均要求 EP > 1，使用 Push 模式，分发和汇合均按 128 行分块。测试 HotReplica 时关闭 VeOmni 独立的 EP 负载均衡器。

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
| Clamped SwiGLU | EP=4 | 8192 tokens |
| MegaGate | 单卡 | 8192 tokens，分别测试纯文本和图文混合，图文组每 3 个 token 中有 1 个视觉位置 |
| MegaMHC | 单卡 | 8192 tokens |
| 两层前反向 | EP=2 | 256 tokens |
| 两层训练 | EP=4 | 每步 256 个字节，共 200 步 |

小模型从随机权重开始训练，使用两个不同数据分片中的对话文本，按 UTF-8 字节预测下一字节。原生实现与融合实现使用相同的初始参数和输入，采用 BF16、FP32 主权重和 AdamW，学习率为 3e-4。每 20 步在固定的 8,192 个验证目标上计算一次 Loss。

### 4.2 Qwen3.5-35B-A3B

| 项目 | 设置 |
| --- | --- |
| 并行策略 | 16 个 rank，Torch FSDP2 或 Hyper FSDP，EP=4，`expert_fsdp_shard_dim=1` |
| 训练配置 | BF16，序列长度 8,192，全局批量 16，微批量 1，AdamW，峰值学习率 1e-5 |
| 数据 | LLaVA 中英图文、LLaVA-Video 视频与 Tulu-3 SFT 对话 |
| 路由设置 | 40 层均从每个 EP 组首个 rank 持有的 64 个专家中动态选择 Top-8 |
| 性能测试 | 每组 320 条序列，训练 20 步，前 10 步预热 |
| 精度测试 | Hyper FSDP，每组 3,200 条序列，训练 200 步，随机种子 42 |

两组均使用 MegaMoE。为构造持续偏载，测试脚本将每层路由器的候选范围从 256 个专家限制为编号 0–63 的专家。路由器仍根据输入计算分数并参与训练。两组的候选范围、训练样本和预训练权重相同，仅切换 HotReplica 开关。

精度测试启用 `train.enable_full_determinism=true`，并设置以下环境变量。

```bash
export HCCL_DETERMINISTIC=strict
export NPU_DETERMINISTIC=1
```

## 5. 性能

### 5.1 DeepSeek-V4.1 算子与模块

**MegaMHC 的耗时降幅最大。** 在相同的 Attention 输出和残差输入下，完成 FFN 输入准备及反向计算的时间从 37.34 ms 降至 12.41 ms。下表按模块分别计时，各项降幅不能直接相加估算整模收益。

| 场景 | 对照实现 | 对照耗时（ms） | 融合耗时（ms） | 耗时降低 |
| --- | --- | ---: | ---: | ---: |
| Clamped SwiGLU | fused_npu | 75.6346 | 60.8344 | 19.57% |
| MegaGate 纯文本 | VeOmni eager | 2.1446 | 1.9680 | 8.23% |
| MegaGate 图文 | VeOmni eager | 2.1665 | 1.9564 | 9.70% |
| MegaMHC | VeOmni CANN | 37.3421 | 12.4139 | 66.76% |
| MegaMHC | VeOmni eager | 41.0016 | 12.5529 | 69.38% |

两种实现使用相同的输入、参数和上游梯度，预热后交替运行六轮，取各轮平均耗时的中位数。路由和 mHC 每轮执行 10 次，专家每轮执行 5 次，专家耗时取最慢的 rank。

### 5.2 何时开启 HotReplica

**Qwen3.5-35B-A3B 整模训练。** 在上述受控偏载下，开启 HotReplica 后，两种 FSDP 的峰值显存均下降。Torch FSDP2 的平均步时缩短 1.57%，Hyper FSDP 的平均步时基本持平。

| 并行策略 | 关闭 HotReplica（秒/步） | 开启 HotReplica（秒/步） | 步时缩短 | 峰值显存变化（GiB） |
| --- | ---: | ---: | ---: | ---: |
| Torch FSDP2 | 4.5829 | 4.5109 | 1.57% | 40.20 → 38.43 |
| Hyper FSDP | 4.4635 | 4.4595 | 0.09% | 40.61 → 38.80 |

步时取第 11–20 步每步最慢 rank 的耗时均值，峰值显存取全部 rank 的最大分配量。两种并行策略下，开启组的每个 rank 均记录到 1,600 次带副本的前向执行，包含梯度检查点重计算。

**专家算子单独计时。** 在 EP=4 下，全部请求都发往同一张卡上的 64 个专家。HotReplica 在 35 次调用中均创建了副本，由其他卡分担计算。

| 专家请求分布 | 关闭 HotReplica | 开启 HotReplica | 专家前反向耗时缩短 |
| --- | ---: | ---: | ---: |
| 全部请求集中在一张卡 | 28.83 ms | 22.50 ms | **21.97%** |

测试配置为 `hidden_size=2048`、`moe_intermediate_size=512`、`num_experts=256`、`top_k=8`。表中收益仅覆盖专家前反向。实际训练时，建议用相同数据对比开关前后的整模步时，确认稳定缩短后再保留 HotReplica。

## 6. 精度

### 6.1 DeepSeek-V4.1 小模型训练

**原生实现与融合实现的 Loss 下降趋势一致。** 启用 MegaMoE、MegaGate 和 MegaMHC 后，第 200 步验证集 Loss 为 2.860，原生实现为 2.827。

下图按步展示训练 Loss 和 Grad Norm。验证集 Loss 在训练前和每 20 步评估一次。

![两层小模型的训练 Loss、验证集 Loss 和 Grad Norm](assets/megakernels/toy/toy.png)

### 6.2 DeepSeek-V4.1 路由与梯度

在 EP=2 的两层模型上，原生实现与融合实现使用相同的权重和输入。启用 MegaMoE、MegaGate、MegaMHC 和 HotReplica 后，**1,024 次 Top-K 路由选择的专家集合全部一致**。

| 对比指标 | 输出 | 输入梯度 | 参数梯度 |
| --- | ---: | ---: | ---: |
| 相对 L2 误差 | 0.078% | 0.334% | 0.745% |

各项误差取两个 rank 中的较大值。参数梯度按每个 rank 的 50 个参数拼接后计算。

### 6.3 Qwen3.5-35B-A3B 整模训练

在 Hyper FSDP 下，两组均启用 MegaMoE，仅切换 HotReplica 开关。200 步共 3,200 对输入和学习率全部匹配。开启组每个 rank 均记录到 16,000 次带副本的前向执行，覆盖全部 200 步。

**两组 Loss 下降趋势一致，Grad Norm 在个别步骤差异较大。** 关闭和开启 HotReplica 时，最后 20 步的平均 Loss 分别为 0.92362 和 0.92367。两组从第 2 步开始出现数值差异。第 187 步的 Grad Norm 差异最大，分别为 1.1182 和 0.7713。

![Qwen3.5-35B-A3B 受控偏载下的 200 步 Loss、Grad Norm 及逐步最大绝对差](assets/megakernels/results/precision.png)

图中上排展示每步 16 个 rank 的均值，下排展示同一步各 rank 中最大的绝对差。200 步内，Loss 和 Grad Norm 的最大绝对差分别为 0.01109 和 0.34694。

### 6.4 算子前反向精度

下表对比相同输入、权重和上游梯度下的计算结果，误差均为相对 L2 误差。

| 算子 | 对照实现 | 输出 | 梯度 |
| --- | --- | --- | --- |
| Clamped SwiGLU | `fused_npu` | 一致 | 输入误差 0.0182%，Gate/Up 权重误差 0.0066%，路由权重和 Down 权重误差均为 0 |
| MegaGate | `eager` | 纯文本和图文路由的专家集合、对应权重及 logits 均一致 | 输入和投影权重误差均为 0 |
| MegaMHC | `cann` | 5 个输出的最大误差为 0.028% | 9 类梯度的最大误差为 0.325% |
| HotReplica 偏载测试 | MegaMoE | 一致 | 输入和路由权重误差均为 0，Gate/Up 和 Down 权重误差均约为 0.061% |

## 7. 附录

- [VeOmni 接入代码](https://github.com/Cui-yshoho/VeOmni/tree/eb6abe706246b6a7ee61a4c222a098709d5e387a)
- 实验复现说明 · [算子与整模训练](assets/megakernels/benchmark/README.md) · [DeepSeek-V4.1 小模型](assets/megakernels/toy/README.md)
- [算子性能与精度原始数据](assets/megakernels/results)
- DeepSeek-V4.1 小模型训练精度（CSV） · [原生实现](assets/megakernels/toy/native.csv) · [融合实现](assets/megakernels/toy/fused.csv)
- Qwen3.5-35B-A3B 受控偏载整模训练（CSV） · [Torch FSDP2 性能](assets/megakernels/results/perf/fsdp2/steps.csv) · [Hyper FSDP 性能](assets/megakernels/results/perf/hyper_fsdp2/steps.csv) · [200 步精度](assets/megakernels/results/precision/hyper_fsdp2/steps.csv)
