# VeOmni + Hyper MegaMoE 实验报告

2026 年 12 月 21 日，在单机 16 个 Ascend A3 rank 上使用 Hyper FSDP 和 EP=4 训练 Qwen3.5-35B-A3B。原生 MoE 平均每步 4.0274 秒，MegaMoE 使用 VeOmni 默认的 Push 128 时为 **3.5992 秒，步时降低 10.63%**。

另行进行的 200 步整模确定性对照中，16 个 rank 共 3,200 对记录的 Loss 和 Grad Norm 逐项相等，最大绝对差均为 0。

## 1. 安装和启用

在已有的 VeOmni Ascend 环境中激活 CANN，安装 [PyPI 上的 HyperMulticore 0.5.0](https://pypi.org/project/hyper-multicore/0.5.0/)，在启动训练前加载算子环境。

```bash
source /path/to/cann/set_env.sh
python -m pip install hyper-multicore==0.5.0
source "$(command -v hyper_multicore_set_env.bash)"
```

使用包含 [VeOmni PR #1545](https://github.com/ByteDance-Seed/VeOmni/pull/1545) 的代码，在训练 YAML 中选择 MegaMoE。适配要求 EP > 1，专家使用 BF16 SwiGLU、合并的 gate/up 权重且不启用激活截断。

```yaml
model:
  ops_implementation:
    moe_implementation: fused_hyper_megamoe
```

VeOmni 的 NPU 默认后端仍为 `fused_npu`。选择 `fused_hyper_megamoe` 后，[适配代码 dfac1ab7](https://github.com/Cui-yshoho/VeOmni/blob/dfac1ab75778aeac91ad07ac7758dba14905e288/veomni/ops/kernels/moe_experts/standard/hyper_megamoe.py) 显式使用 Push，dispatch 和 combine 分块均为 128 行。复现默认配置时保持 `VEOMNI_MEGAMOE_SPLIT` 未设置。要调整分块，在所有 rank 上将该变量设为相同的 128 正整数倍，例如 `VEOMNI_MEGAMOE_SPLIT=256`。通信模式仍为 Push。

## 2. 性能和显存

| Hyper FSDP 方案 | 平均秒/步 | 中位秒/步 | 相对原生步时 | 峰值 allocated / reserved（GiB） |
| --- | ---: | ---: | ---: | ---: |
| 原生 MoE | 4.0274 | 4.0261 | 基线 | 38.77 / 44.04 |
| MegaMoE，VeOmni 默认 Push 128 | 3.5992 | 3.5933 | -10.63% | 38.83 / 44.05 |
| MegaMoE，PyPI 0.5.0 默认 Pull 4096 | 4.1951 | 4.1876 | +4.17% | 39.10 / 43.99 |

每组运行 20 步，关闭 profiling。每步取 16 个 rank 中的最大耗时，统计第 11–20 步。显存取所有步骤和 rank 的峰值。新默认配置直接使用 VeOmni 适配代码，10 个计时步都快于对应的原生步骤。每个配置只跑了一轮，结果仅覆盖本次硬件、并行策略和数据分布。

### 分块对照

| 调度配置 | 平均秒/步 | 相对原生步时 |
| --- | ---: | ---: |
| Pull 256 | 4.0818 | +1.35% |
| Push 256 | 4.0102 | -0.43% |
| Push 128，临时脚本 | 3.5943 | -10.75% |

分块均为 256 行时，Push 较 Pull 每步少用约 72 毫秒。保持 Push，将分块从 256 行降至 128 行后，每步再减少约 416 毫秒。新默认配置与临时 Push 128 对照的平均步时相差 0.14%。上述结果反映端到端步时变化，不能单独量化各通信或计算内核的贡献。

性能测试使用 320 条不同的 8,192 token 序列，来自 640 条 LLaVA 中英图文记录、10 条循环使用的 LLaVA-Video 和 3,258 段去重 Tulu-3 SFT 对话。每条序列含两张图片和 20 帧视频，多段对话共用上下文。各组逐步逐 rank 的 token ID 哈希、长度和学习率一致，首步 40 层的专家路由计数逐项一致。

[下载 20 步耗时 CSV](assets/csv/megamoe_hyper_fsdp_step_time.csv)

## 3. 整模训练精度

在提交 `dfac1ab7` 上，原生 MoE 和 MegaMoE Push 128 分别从同一份预训练权重开始，各训练 200 步。随机种子为 42，启用 `enable_full_determinism`、`HCCL_DETERMINISTIC=strict` 和 `NPU_DETERMINISTIC=1`。两份解析配置仅 MoE 实现和输出目录不同。

精度测试独立构造了 3,200 条不同的 8,192 token 序列，使用 31,923 段去重 Tulu-3 SFT 对话、1,800 条 LLaVA 中英图文记录和 10 条 LLaVA-Video。图文与视频素材复用。每组训练一遍，共处理 26,214,400 个输入 token。

| 指标 | 原生 MoE | MegaMoE Push 128 |
| --- | ---: | ---: |
| Loss 全程均值 | 0.63074785 | 0.63074785 |
| Loss 最后 20 步均值 | 0.60666934 | 0.60666934 |
| Loss 第 200 步 | 0.61769433 | 0.61769433 |
| Grad Norm 全程均值 | 0.62330716 | 0.62330716 |
| Grad Norm 最后 20 步均值 | 0.55706687 | 0.55706687 |
| Grad Norm 第 200 步 | 0.53634757 | 0.53634757 |

训练器按有效监督 token 数加权每个 rank 的 Loss，表中各步指标取 16 个 rank 的均值。逐 rank 对比原始记录，3,200 对完整微批次哈希、token ID 哈希、序列长度和学习率均匹配。完整哈希包含标签、图像和视频张量。Loss 与 Grad Norm 均为有限值，在汇总和四舍五入前已逐项相等。

![200 步 Loss 和 Grad Norm 曲线重合，右侧为逐步差值](assets/megamoe_hyper_fsdp_precision.png)

[下载 200 步精度 CSV](assets/csv/megamoe_hyper_fsdp_precision.csv)

这次整模验证覆盖 200 步记录的两个指标，未逐元素对比全部参数、梯度或优化器状态。另行进行的 EP=2 算子测试与 FP32 参考对比，输出、输入梯度、路由权重梯度和两组专家权重梯度的相对 L2 误差均小于 3%，空专家权重梯度为零。

## 4. 复现配置

| 项目 | 设置 |
| --- | --- |
| 训练环境 | Python 3.12，Torch 2.10.0，torch-npu 2.10.0.post7，CANN 9.2.0，Transformers 5.24.1，HyperMulticore 0.5.0 |
| 代码版本 | HyperParallel `f5700466`，VeOmni 基于 `85623c83`。性能基线和 Pull 4096 使用 `79b221de`，分块对照使用 `2f32329d`，新默认复测使用 `abc6b3d8`，最终提交 `dfac1ab7` 仅补充测试跳过条件 |
| 并行与分片 | Hyper FSDP，SP=1，EP=4，普通参数分片数 16，专家分片数 4，`expert_fsdp_shard_dim=1` |
| 通信 | 前后向预取深度均为 1，`comm_fusion=false`，`comm_fusion_vit=true` |
| 批量与精度 | 全局批量 16，微批量 1，梯度累加 1，BF16 参数，FP32 归约，非重入完全重算 |
| 优化器 | AdamW，学习率从 1e-5 按余弦调度降至 1e-7，最大梯度范数 1.0 |

[VeOmni 算子使用说明](https://github.com/Cui-yshoho/VeOmni/blob/dfac1ab75778aeac91ad07ac7758dba14905e288/docs/usage/ops.md#hyper-megamoe)
