# VeOmni + HyperMulticore MegaKernel 实验报告

## 1. 核心结论

- **性能**　DeepSeek-V4.1 标准尺寸下，Clamped SwiGLU 专家前反向耗时降低 **19.42%**，MegaGate 纯文本和图文路由分别降低 **8.23%** 和 **9.79%**。MegaMHC 融合 Attention 输出到 FFN 输入的计算后，较 CANN 实现耗时降低 **66.87%**。
- **负载均衡**　HotReplica 在单个 EP rank 承接全部请求的偏载测试中降低耗时 **17.91%**。Qwen3.5-35B-A3B 图文视频训练未触发复制，Torch FSDP2 和 Hyper FSDP 平均步时分别增加 2.29% 和 0.92%。该负载建议沿用普通 MegaMoE。
- **精度**　DeepSeek-V4.1 两层联测采用 CANN mHC 时，四项全开与基线的 1,024 次路由决策全部对齐，参数梯度相对 L2 误差为 **0.745%**。两层 Toy 模型训练 200 步后，原生、三项融合、四项全开的验证集 Loss 分别为 2.851、2.869 和 2.843。Qwen3.5 的 200 步确定性对照中，开启与关闭 HotReplica 的 Loss 和 Grad Norm 逐步对齐，本组未触发复制。

## 2. 启用方式

在 [VeOmni 开发分支](https://github.com/Cui-yshoho/VeOmni/tree/a875a79a6171931b5e89818f05ab5914728b27a4) 的 Ascend 环境中安装 HyperMulticore。PyTorch 2.10.0 搭配 `torch-npu==2.10.0.post7`。

```bash
source /path/to/cann/set_env.sh
python -m pip install hyper-multicore==0.5.0
source "$(command -v hyper_multicore_set_env.bash)"
```

**Qwen3.5 的 HotReplica** 在训练 YAML 中选择以下实现。关闭时使用 `fused_hyper_megamoe`。两组沿用 Push，分发与汇合均为 128 行。EP 必须大于 1，关闭 VeOmni 独立的 EP 负载均衡器。

```yaml
model:
  ops_implementation:
    moe_implementation: fused_hyper_megamoe_hot_replica
```

**DeepSeek-V4.1** 在 SeedOmni 的 LLM 模块下配置。模型提供 `swiglu_limit` 时，两种 MegaMoE 后端都会在 SiLU 前裁剪 gate，并对 up 做对称裁剪。路由和 mHC 两项可分别移除以恢复原有实现。

```yaml
ops_implementation:
  moe_implementation: fused_hyper_megamoe
  moe_router_implementation: hyper_megagate
  mhc_implementation: cann
  rms_norm_implementation: torch_npu
  mhc_boundary_implementation: hyper_megamhc
```

上述配置使用普通 MegaMoE。复现两层四项联测时，将专家实现改为 `fused_hyper_megamoe_hot_replica`。

MegaGate 使用模型的 FP32 投影及文本、视觉修正偏置，支持强制图像均匀路由。路由回放沿用 VeOmni 的原有逻辑。评分函数使用 `sqrtsoftplus`，Top-K 大于 1 时启用权重归一化。

MegaMHC 要求 BF16、四路残差和 20 轮 Sinkhorn。A3 上建议保留 `mhc_implementation: cann`，关闭融合时仅移除 `mhc_boundary_implementation`，使两侧其余 mHC 计算保持一致。

## 3. 实验配置

| 项目 | 配置 |
| --- | --- |
| 设备 | 单机 Ascend A3，16 个逻辑设备，每个 64 GiB |
| 训练环境 | CANN 9.2.0，PyTorch 2.10.0，torch-npu 2.10.0.post7，HyperMulticore 0.5.0 |
| 软件 | VeOmni 主线 `18973f40`，接入版本 `a875a79a`。Qwen3.5 整模数据沿用合并主线前的 `6c8bae07`，MegaMoE 适配文件一致。Transformers 5.27.0，HyperParallel `f5700466` |
| 整模 | Qwen3.5-35B-A3B，BF16，EP=4，专家分片维度 1，AdamW，峰值学习率 1e-5 |
| 数据 | LLaVA 中英图文、LLaVA-Video 与 Tulu-3 SFT 对话混合，每条序列 8,192 tokens。全局批量 16，微批量 1 |
| 性能 | 每组 320 条序列，20 步，前 10 步预热。按步取 16 个 rank 的最大耗时，再求均值 |
| 确定性精度 | 每组 3,200 条序列，同一份预训练权重，200 步，随机种子 42，启用 `enable_full_determinism`、`HCCL_DETERMINISTIC=strict`、`NPU_DETERMINISTIC=1` |

**算子基准** 固定随机输入、参数、路由条件和上游梯度。每个 rank 使用 8,192 tokens，预热后交替执行六轮，取每轮前反向平均耗时的中位数。路由和 mHC 每轮 10 次，专家每轮 5 次并取最慢 rank。未使用 DeepSeek-V4.1 预训练权重。

| 对象 | 测试尺寸 |
| --- | --- |
| MegaGate | 单 rank，H=5120，384 个专家，Top-6。图文用例每三个 token 标记一个视觉位置 |
| MegaMHC | 单 rank，H=5120，四路残差，20 轮 Sinkhorn。对照包含 post、pre、collapse 与 RMSNorm |
| Clamped SwiGLU | EP=4，H=5120，I=2304，384 个专家，Top-6，裁剪上限 10 |
| HotReplica 偏载 | EP=4，H=2048，I=512，256 个专家，Top-8。仅选择第一个 rank 所属的 64 个专家 |
| 组合验证 | 两层 V4.1 Backbone，随机初始化，EP=2，每 rank 256 tokens，H=512，16 个专家，Top-2，裁剪上限 1 |

### DeepSeek-V4.1 Toy 训练

两层随机初始化的 V4.1 Backbone，EP=4，隐藏维度 512，16 个专家，Top-2，专家中间维度 128。采用 CANN mHC、NPU RMSNorm 和 BF16，AdamW 使用 FP32 主权重，学习率 3e-4。训练集和验证集分别取自前述多模态数据的两个分片，只使用对话文本，按 UTF-8 字节预测下一字节。每步 4 × 256 个目标，验证集固定为 8,192 个目标。

三组使用相同的初始参数和输入。原生组使用 fused_npu、eager 路由和未融合的层内边界。三项融合组使用裁剪 MegaMoE、MegaGate 和 MegaMHC。四项全开组额外启用 HotReplica，保留自然路由。

## 4. 性能

### 算子与模块前反向

| 场景 | 对照实现 | 对照耗时（ms） | 融合耗时（ms） | 耗时降低 |
| --- | --- | ---: | ---: | ---: |
| Clamped SwiGLU | fused_npu | 75.5635 | 60.8881 | 19.42% |
| MegaGate 纯文本 | VeOmni eager | 2.1338 | 1.9581 | 8.23% |
| MegaGate 图文 | VeOmni eager | 2.1669 | 1.9547 | 9.79% |
| MegaMHC | VeOmni CANN | 37.2982 | 12.3576 | 66.87% |
| MegaMHC | VeOmni eager | 41.0544 | 12.4946 | 69.57% |
| HotReplica 偏载 | MegaMoE | 28.4084 | 23.3207 | 17.91% |

![算子与模块前反向耗时](assets/megakernels/results/operators.png)

CANN 9.2.0 的对照使用融合 post 和 NPU RMSNorm，因缺少 pre_mix 接口，pre 阶段使用 eager。偏载测试中，35 次 HotReplica 调用全部提交副本。

### Qwen3.5-35B-A3B 整模训练

| 并行策略 | MegaMoE（秒/步） | 开启 HotReplica（秒/步） | 步时变化 | 副本提交次数 |
| --- | ---: | ---: | ---: | ---: |
| Torch FSDP2 | 3.6950 | 3.7796 | +2.29% | 0 |
| Hyper FSDP | 3.6138 | 3.6471 | +0.92% | 0 |

为判断副本未生效的原因，另取前篇同一负载第 1、11、20 步的路由计数，按 40 层、4 个 EP 组回放。480 组样本中，最忙 rank 的接收量与组内均值之比中位数为 1.095，最高为 1.295。HyperMulticore 0.5.0 的规划器对全部样本都保留原始放置，与整模实测一致。此时仍需执行规划，没有副本带来的计算收益。

### Toy 模型 HotReplica 步时

在相同的 4 个 A3 rank 上分两组交替切换 HotReplica。每轮重新初始化，运行 80 步，按最慢 rank 统计后 60 步。单位为毫秒。

| 运行顺序 | 关闭均值 | 开启均值 | 关闭中位数 | 开启中位数 |
| --- | ---: | ---: | ---: | ---: |
| 关、开、开、关 | 101.58 | 59.21 | 61.83 | 59.50 |
| 开、关、关、开 | 74.09 | 69.92 | 53.64 | 55.39 |

两组均未触发副本。第一组关闭时有两步耗时超过 2 秒，第二组开关两侧均出现超过 1 秒的长步。保留所有计时样本后，两组中位步时的变化方向相反，未观察到稳定加速。

## 5. 精度

### DeepSeek-V4.1 Toy 训练曲线

三组训练 Loss 和验证集 Loss 整体下降，Loss 与 Grad Norm 全程有限。最后 20 步训练 Loss 均值依次为 2.854、2.854 和 2.831。第 200 步四项全开与原生的验证集 Loss 相差 0.0084。该实验验证短程训练趋势，未覆盖完整预训练模型的收敛。

![Toy 模型训练、验证 Loss 和梯度范数](assets/megakernels/toy/toy.png)

四项全开时，每个 rank 共记录 576 次规划调用，包括训练 400 次和验证 176 次。候选方案与实际复制次数均为 0。该尺寸下每层全组仅有 2,048 个专家请求，即使全部落在一个 rank 上，规划器估算的计算节省也不足以抵消复制成本。


### DeepSeek-V4.1 两层组合验证

两侧使用相同的随机初始化权重和输入。基线使用原生专家、eager 路由和未融合的层内边界。每行在两侧同时设置表中的 mHC 和 RMSNorm 后端，实验侧再开启四项能力。误差取两个 rank 的较大值，参数梯度按每个 rank 的 50 个参数拼接后计算。路由变化按 token 的 Top-K 专家集合统计。

| mHC | RMSNorm | 输出相对误差 | 输入梯度相对误差 | 参数梯度相对误差 | 路由变化数 |
| --- | --- | ---: | ---: | ---: | ---: |
| eager | eager | 0.436% | 0.574% | 5.329% | 4 |
| eager | torch_npu | 0.436% | 0.574% | 5.329% | 4 |
| cann | eager | 0.078% | 0.334% | 0.745% | 0 |
| cann | torch_npu | 0.078% | 0.334% | 0.745% | 0 |

只替换 RMSNorm 仍有 4 次路由变化。切换 mHC 后，路由全部对齐。当前 CANN 版本的 pre_mix 仍走 eager，主要变化在 post 的残差更新。eager 在矩阵乘前将混合系数转为 BF16。单独对比边界时，MegaMHC 与 CANN 的残差输出相同。

在 eager 对照中，单独开启 MegaMHC 即可复现 4 次路由变化。固定基线专家集合后，参数梯度相对误差从 5.33% 降至 2.11%。这说明 Top-K 切换放大了数值差异。表中各组均使用实际路由。

### 算子前反向

| 对象 | 输出 | 梯度 |
| --- | --- | --- |
| Clamped SwiGLU | 与 fused_npu 一致 | 输入相对误差 0.0182%，Gate/Up 为 0.0066%，其余两项为 0 |
| MegaGate | 文本和图文各 8,192 次路由，专家集合、对应权重与 logits 一致 | 输入和投影权重梯度相对误差均为 0 |
| MegaMHC | 与 CANN 比较，五个输出最大相对误差 0.028% | 九类梯度最大相对误差 0.325% |
| HotReplica 偏载 | 与普通 MegaMoE 一致 | 输入和路由梯度相对误差为 0，两组专家权重梯度约为 0.061% |

### Qwen3.5-35B-A3B 整模确定性对照

Hyper FSDP 下，200 步共 3,200 对记录的输入和学习率一致，Loss 与 Grad Norm 逐步对齐，逐 rank 最大绝对差均为 0。活跃副本的精度由上表的偏载测试单独验证。

![200 步 Loss 和 Grad Norm 以及各步最大绝对差](assets/megakernels/results/precision.png)

## 6. 附录

- [Toy 复现说明](assets/megakernels/toy/README.md) · [原生训练](assets/megakernels/toy/native.csv) · [三项融合](assets/megakernels/toy/fused.csv) · [四项全开](assets/megakernels/toy/hot.csv) · [开关计时](assets/megakernels/toy/paired.csv) · [反序计时](assets/megakernels/toy/reverse.csv)

- [VeOmni 接入代码](https://github.com/Cui-yshoho/VeOmni/tree/a875a79a6171931b5e89818f05ab5914728b27a4) · [复现说明](assets/megakernels/benchmark/README.md) · [开发与验收清单](assets/megakernels/TASKS.md)
- [Torch FSDP2 性能 CSV](assets/megakernels/results/perf/fsdp2/steps.csv) · [Hyper FSDP 性能 CSV](assets/megakernels/results/perf/hyper_fsdp2/steps.csv) · [200 步精度 CSV](assets/megakernels/results/precision/hyper_fsdp2/steps.csv)
- [路由回放结果](assets/megakernels/results/replay.json) · [偏载测试](assets/megakernels/results/skew.json) · [裁剪专家](assets/megakernels/results/clamp.json) · [文本路由](assets/megakernels/results/gate_text_8192.json) · [图文路由](assets/megakernels/results/gate_mixed_8192.json)
- [MegaMHC 与 CANN](assets/megakernels/results/mhc_cann_8192.json) · [MegaMHC 与 eager](assets/megakernels/results/mhc_8192.json) · [两层对照 rank 0](assets/megakernels/results/cann_ablation_0.json) · [两层对照 rank 1](assets/megakernels/results/cann_ablation_1.json)
- [前篇 · VeOmni + Hyper MegaMoE 实验报告](veomni_megamoe_report.md) · [完整算子和消融数据](assets/megakernels/results)
