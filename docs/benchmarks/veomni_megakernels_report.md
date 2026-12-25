# VeOmni + HyperMulticore MegaKernel 实验报告

## 1. 核心结论

| 训练场景 | 建议配置 | 选择依据 |
| --- | --- | --- |
| DeepSeek-V4.1 使用带裁剪的 SwiGLU 专家 | 启用 MegaMoE，沿用模型的裁剪上限 | 专家前反向耗时缩短 **19.42%** |
| DeepSeek-V4.1 进行文本或图文混合训练 | 使用 MegaGate 完成 Top-K 路由 | 纯文本和图文路由耗时分别缩短 **8.23%** 和 **9.79%** |
| DeepSeek-V4.1 使用四路残差和 20 轮 Sinkhorn | 选择 MegaMHC，其余 mHC 操作自动使用 CANN | 从 Attention 输出到 FFN 输入的计算耗时较 CANN 缩短 **66.87%** |
| 各卡处理的专家请求量接近，如本次 Qwen3.5-35B-A3B 图文视频训练 | 使用 MegaMoE，关闭 HotReplica | 两种 FSDP 配置下，关闭 HotReplica 的平均步时都更短 |
| 请求持续集中在少数专家，其他卡需要等待这些专家完成计算 | 在 MegaMoE 上试用 HotReplica，按整模步时决定是否保留 | 请求全部集中在一张卡的压力测试中，复制专家后，专家前反向耗时缩短 **17.91%** |

**精度**　DeepSeek-V4.1 两层小模型训练 200 步，原生实现与融合实现的 Loss 下降趋势一致。Qwen3.5-35B-A3B 的 200 步确定性训练中，开启与关闭 HotReplica 的 Loss 和 Grad Norm 逐步对齐。

## 2. 启用方式

在 [VeOmni 开发分支](https://github.com/Cui-yshoho/VeOmni/tree/3d4637a3e1ba63810672f177980f689ca6b0ae67) 的 Ascend 环境中安装 HyperMulticore。PyTorch 2.10.0 搭配 `torch-npu==2.10.0.post7`。

```bash
source /path/to/cann/set_env.sh
python -m pip install hyper-multicore==0.5.0
source "$(command -v hyper_multicore_set_env.bash)"
```

### 2.1 DeepSeek-V4.1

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
| MegaMoE | Gate 和 Up 权重合并存储 | 模型设置 `swiglu_limit` 时自动应用裁剪，无需额外开关 |
| MegaGate | 评分函数为 `sqrtsoftplus`，Top-K 大于 1 时归一化权重 | 文本与图像可使用不同的路由偏置 |
| MegaMHC | 四路残差，20 轮 Sinkhorn | 融合 Attention 输出到 FFN 输入的计算，其余 mHC 操作自动使用 CANN。关闭融合时改为 `mhc_implementation: cann` |

MegaMHC 依赖 `cann_ops_transformer`。`rms_norm_implementation` 仅控制融合范围外的 RMSNorm。

### 2.2 Qwen3.5-35B-A3B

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

## 3. 实验配置

实验在单机 Ascend A3 上进行，使用 CANN 9.2.0、PyTorch 2.10.0、torch-npu 2.10.0.post7、HyperMulticore 0.5.0 和 Transformers 5.27.0。

### 3.1 DeepSeek-V4.1

| 实验 | 并行与规模 | 验证内容 |
| --- | --- | --- |
| 专家计算 | EP=4，隐藏维度 5,120，专家中间维度 2,304，384 个专家，Top-6 | 裁剪上限为 10 的 SwiGLU |
| 路由 | 单卡，隐藏维度 5,120，384 个专家，Top-6 | 纯文本及图文混合，图文组每三个 token 中有一个视觉位置 |
| mHC | 单卡，隐藏维度 5,120，四路残差，20 轮 Sinkhorn | 残差更新、混合权重计算、多路合并及 RMSNorm |
| 两层前反向 | EP=2，每个 rank 256 个 token | 比较输出、梯度和 Top-K 专家集合 |
| 两层小模型训练 | EP=4，每个 rank 256 个训练目标，200 步 | 比较训练 Loss、验证集 Loss 和 Grad Norm |

算子测试使用标准模型尺寸，每个 rank 处理 8,192 个 token。两层小模型从随机权重开始，隐藏维度为 512，专家中间维度为 128，共 16 个专家，Top-2，裁剪上限为 1。

小模型使用两个不同数据分片中的对话文本，按 UTF-8 字节预测下一字节。三组训练使用相同的初始参数和输入，采用 BF16、FP32 主权重和 AdamW，学习率为 3e-4。每 20 步在固定的 8,192 个验证目标上计算一次 Loss。

### 3.2 Qwen3.5-35B-A3B

| 项目 | 设置 |
| --- | --- |
| 并行策略 | 16 个 rank，Torch FSDP2 或 Hyper FSDP，EP=4，`expert_fsdp_shard_dim=1` |
| 训练配置 | BF16，序列长度 8,192，全局批量 16，微批量 1，AdamW，峰值学习率 1e-5 |
| 数据 | LLaVA 中英图文、LLaVA-Video 视频与 Tulu-3 SFT 对话 |
| 性能测试 | 每组 320 条序列，训练 20 步，前 10 步预热 |
| 精度测试 | Hyper FSDP，每组 3,200 条序列，训练 200 步，随机种子 42 |

精度测试从同一份预训练权重开始，启用 `train.enable_full_determinism=true`，并设置以下环境变量。

```bash
export HCCL_DETERMINISTIC=strict
export NPU_DETERMINISTIC=1
```

## 4. 性能

### 4.1 DeepSeek-V4.1 算子与模块

**MegaMHC 的耗时降幅最大。** 在相同的 Attention 输出和残差输入下，完成 FFN 输入准备及反向计算的时间从 37.30 ms 降至 12.36 ms。下表按模块分别计时，各项降幅不能直接相加估算整模收益。

| 场景 | 对照实现 | 对照耗时（ms） | 融合耗时（ms） | 耗时降低 |
| --- | --- | ---: | ---: | ---: |
| Clamped SwiGLU | fused_npu | 75.5635 | 60.8881 | 19.42% |
| MegaGate 纯文本 | VeOmni eager | 2.1338 | 1.9581 | 8.23% |
| MegaGate 图文 | VeOmni eager | 2.1669 | 1.9547 | 9.79% |
| MegaMHC | VeOmni CANN | 37.2982 | 12.3576 | 66.87% |
| MegaMHC | VeOmni eager | 41.0544 | 12.4946 | 69.57% |

两种实现使用相同的输入、参数和上游梯度，预热后交替运行六轮，取各轮平均耗时的中位数。路由和 mHC 每轮执行 10 次，专家每轮执行 5 次，专家耗时取最慢的 rank。

### 4.2 何时开启 HotReplica

**Qwen3.5-35B-A3B 图文视频训练建议关闭 HotReplica。** 两组均使用 MegaMoE，仅切换 HotReplica 开关。

| 并行策略 | 关闭 HotReplica（秒/步） | 开启 HotReplica（秒/步） | 开启后步时变化 |
| --- | ---: | ---: | ---: |
| Torch FSDP2 | **3.6950** | 3.7796 | 增加 2.29% |
| Hyper FSDP | **3.6138** | 3.6471 | 增加 0.92% |

按第 11–20 步每步最慢的 rank 计算平均步时。两种并行策略下，规划器都没有创建副本。开启 HotReplica 后，系统仍需评估各卡负载，但没有其他卡分担专家计算。

**当请求高度集中时，HotReplica 可以让空闲卡分担计算。** 在 EP=4 的压力测试中，全部请求都发往同一张卡上的 64 个专家。HotReplica 在 35 次调用中均创建了副本。

| 专家请求分布 | 关闭 HotReplica | 开启 HotReplica | 专家前反向耗时缩短 |
| --- | ---: | ---: | ---: |
| 全部请求集中在一张卡 | 28.41 ms | 23.32 ms | **17.91%** |

对于新数据，先查看每个 EP 组内各卡接收的专家请求量。如果请求长期集中在少数卡，再用相同数据对比开关前后的整模步时。只有实际创建了副本、整模步时也稳定缩短时，才建议保留 HotReplica。

## 5. 精度

### 5.1 DeepSeek-V4.1 小模型训练

**三组训练的验证集 Loss 均从约 5.63 降至 2.82–2.83。** 训练期间 Loss 和 Grad Norm 均为有限值。此次验证覆盖随机初始化小模型的 200 步训练趋势。

| 训练方案 | 最后 20 步训练 Loss 均值 | 第 200 步验证集 Loss |
| --- | ---: | ---: |
| 原生专家、eager 路由和 CANN mHC | 2.833 | 2.825 |
| MegaMoE + MegaGate + MegaMHC | 2.835 | 2.832 |
| MegaMoE + MegaGate + MegaMHC + HotReplica | 2.843 | 2.831 |

第三组允许复制专家，但训练和验证期间均未创建副本。因此，三组结果可以用于比较训练趋势，不能据此判断复制专家是否改善精度。

![两层小模型的训练 Loss、验证集 Loss 和 Grad Norm](assets/megakernels/toy/toy.png)

### 5.2 DeepSeek-V4.1 路由与梯度

**选择 MegaMHC 后，其余 mHC 操作自动使用 CANN。** 以相同后端的未融合实现为对照，采用 CANN 时，1,024 次 Top-K 路由选择的专家集合全部一致，参数梯度相对误差为 0.745%。

| mHC | RMSNorm | 输出相对误差 | 输入梯度相对误差 | 参数梯度相对误差 | 路由变化数 |
| --- | --- | ---: | ---: | ---: | ---: |
| eager | eager | 0.436% | 0.574% | 5.329% | 4 |
| eager | torch_npu | 0.436% | 0.574% | 5.329% | 4 |
| cann | eager | 0.078% | 0.334% | 0.745% | 0 |
| cann | torch_npu | 0.078% | 0.334% | 0.745% | 0 |

每组使用相同权重和输入，表中报告两个 rank 中较大的相对 L2 误差。只切换 RMSNorm 时，仍有 4 次路由变化。改用 CANN 更新残差后，路由全部对齐。详细对照见附录。

### 5.3 Qwen3.5-35B-A3B 整模训练

Hyper FSDP 下，开启与关闭 HotReplica 的 **Loss 和 Grad Norm 逐步对齐**。200 步共 3,200 对记录，两个指标的最大绝对差均为 0。本组没有创建专家副本，实际启用副本时的梯度对照见附录。

![Qwen3.5-35B-A3B 的 200 步 Loss、Grad Norm 及逐步最大绝对差](assets/megakernels/results/precision.png)

## 6. 附录

### 6.1 HotReplica 负载与计时

| 场景 | 负载情况 | 复制结果 |
| --- | --- | --- |
| Qwen3.5-35B-A3B 路由回放 | 选取 MegaMoE 训练第 1、11、20 步的路由计数，覆盖 40 层和 4 个 EP 组。最忙卡请求量与组内均值之比的中位数为 1.095，最大值为 1.295 | 480 组均保留原始专家分布 |
| DeepSeek-V4.1 小模型 | 每层共 2,048 个专家请求，每个 rank 在训练和验证期间调用规划器 576 次 | 未创建副本 |
| 人工偏载 | EP=4，隐藏维度 2,048，专家中间维度 512，256 个专家，Top-8，全部请求集中到第一个 rank | 35 次调用均创建副本 |

小模型在同一组设备上交替切换 HotReplica。每轮重新初始化，训练 80 步，统计后 60 步的最慢 rank 耗时，单位为毫秒。

| 运行顺序 | 关闭均值 | 开启均值 | 关闭中位数 | 开启中位数 |
| --- | ---: | ---: | ---: | ---: |
| 关、开、开、关 | 101.58 | 59.21 | 61.83 | 59.50 |
| 开、关、关、开 | 74.09 | 69.92 | 53.64 | 55.39 |

第一组关闭时有两步耗时超过 2 秒，第二组开关两侧均出现超过 1 秒的长步。保留全部样本后，两组中位步时的变化方向相反，未观察到稳定加速。

### 6.2 算子数值对照

| 对象 | 输出 | 梯度 |
| --- | --- | --- |
| Clamped SwiGLU | 与 fused_npu 一致 | 输入相对误差 0.0182%，Gate/Up 为 0.0066%，其余两项为 0 |
| MegaGate | 文本和图文各 8,192 次路由，专家集合、对应权重与 logits 一致 | 输入和投影权重梯度相对误差均为 0 |
| MegaMHC | 与 CANN 比较，五个输出最大相对误差 0.028% | 九类梯度最大相对误差 0.325% |
| HotReplica 偏载 | 与普通 MegaMoE 一致 | 输入和路由梯度相对误差为 0，两组专家权重梯度约为 0.061% |

CANN 9.2.0 使用融合的残差更新和 NPU RMSNorm，混合权重计算仍使用 eager。eager 在残差矩阵乘前将混合系数转为 BF16，MegaMHC 与 CANN 的残差输出一致。在 eager 对照中固定基线专家集合后，参数梯度相对误差由 5.33% 降至 2.11%，说明路由变化放大了梯度差异。参数梯度误差按每个 rank 的 50 个参数梯度拼接后计算。

### 6.3 复现与原始数据

DeepSeek-V4.1 小模型训练及 CANN 两层验证使用 VeOmni `5c6c1336`，算子基准使用 `a875a79a`。Qwen3.5 整模实验使用合并主线前的 `6c8bae07` 和 HyperParallel `f5700466`。

- [小模型复现说明](assets/megakernels/toy/README.md) · [原生训练](assets/megakernels/toy/native.csv) · [三项融合](assets/megakernels/toy/fused.csv) · [额外开启 HotReplica](assets/megakernels/toy/hot.csv)
- [小模型开关计时](assets/megakernels/toy/paired.csv) · [反序计时](assets/megakernels/toy/reverse.csv) · [算子性能对比图](assets/megakernels/results/operators.png)
- [VeOmni 接入代码](https://github.com/Cui-yshoho/VeOmni/tree/3d4637a3e1ba63810672f177980f689ca6b0ae67) · [复现说明](assets/megakernels/benchmark/README.md) · [开发与验收清单](assets/megakernels/TASKS.md)
- [Torch FSDP2 性能 CSV](assets/megakernels/results/perf/fsdp2/steps.csv) · [Hyper FSDP 性能 CSV](assets/megakernels/results/perf/hyper_fsdp2/steps.csv) · [200 步精度 CSV](assets/megakernels/results/precision/hyper_fsdp2/steps.csv)
- [路由回放结果](assets/megakernels/results/replay.json) · [偏载测试](assets/megakernels/results/skew.json) · [裁剪专家](assets/megakernels/results/clamp.json) · [文本路由](assets/megakernels/results/gate_text_8192.json) · [图文路由](assets/megakernels/results/gate_mixed_8192.json)
- [MegaMHC 与 CANN](assets/megakernels/results/mhc_cann_8192.json) · [MegaMHC 与 eager](assets/megakernels/results/mhc_8192.json) · [两层对照 rank 0](assets/megakernels/results/cann_ablation_0.json) · [两层对照 rank 1](assets/megakernels/results/cann_ablation_1.json)
- [前篇 · VeOmni + Hyper MegaMoE 实验报告](veomni_megamoe_report.md) · [完整算子和消融数据](assets/megakernels/results)
