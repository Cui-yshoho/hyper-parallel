# Hyper MegaMoE 接入 VeOmni 技术报告

## 1. 结论

- 在 Qwen3.5-35B-A3B 单机 16 rank、EP=4、每 rank 8K 的训练中，启用 MegaMoE 后，Torch FSDP2 和 Hyper FSDP 的三轮中位步时分别降低 **9.77%** 和 **14.67%**。以上对照均使用 expert FSDP `Shard(1)`。
- Hyper FSDP＋MegaMoE 在三轮中均快于 Torch FSDP2＋MegaMoE，中位步时从 **4.3278 s 降至 4.1510 s**，吞吐提升 **4.26%**。Hyper 组开启 ViT 通信融合。
- 原生 MoE 下，expert FSDP 切换到 `Shard(0)` 后，Hyper 中位步时降低 **3.06%**。Profiling 确认专家 FSDP 钩子内的权重和梯度拼接消失。
- MegaMoE 下，Hyper expert FSDP 的 `Shard(0)` 中位步时为 **4.0382 s**，比同后端 `Shard(1)` 降低 2.72%，比 Torch FSDP2＋MegaMoE 降低 6.69%。

## 2. 接入方式

VeOmni 将 `fused_hyper_megamoe` 注册到标准专家算子。适配层调用 HyperMulticore 的 `MegaMoeExperts`，传入 VeOmni 已选出的专家索引、路由权重、EP 通信组以及当前层的本地专家权重，复用已有 router、共享专家、训练入口和 FSDP 包装。支持 BF16、合并 gate/up 权重的 SwiGLU 专家。算子包需要匹配运行环境中的 Torch、torch_npu、Python ABI 和 CANN。

```yaml
model:
  ops_implementation:
    moe_implementation: fused_hyper_megamoe
```

MegaMoE 可分别搭配 Torch FSDP2 和 Hyper FSDP。EP 的 token 路由与 expert FSDP 的权重管理是两层独立的工作。以本实验为例，EP=4 将每层的 256 个专家划为四组，每组 64 个。Expert FSDP=4 再分片保存本组的权重，专家计算前 AllGather 恢复该组权重。

原生 `fused_npu` 路径使用 EP AllToAllV 和 torch_npu grouped GEMM。MegaMoE 将 dispatch、两次专家矩阵乘、SwiGLU 和 combine 交给 HyperMulticore 的融合执行路径，内部可以交错调度通信和计算。Profiler 单列的 HCCL 活动只覆盖可见的 collective。MegaMoE kernel 内部的 EP 通信需要结合该 kernel 的时间线理解。 [HyperMulticore MegaMoE 计算流程](https://github.com/mindspore-ai/hyper-multicore/blob/master/docs/mega_moe.md)

## 3. 性能和显存

单机 16 个 Ascend 910 rank，加载 Qwen3.5-35B-A3B 完整预训练权重，使用每 rank 8,192 token 的平衡合成图文视频数据，运行 VeOmni VLM 训练入口。SP=1、EP=4、FSDP shard=16、expert FSDP shard=4、replicate=1。Micro batch size=1、梯度累加=1、GBS=16。

AdamW 学习率 1e-5，cosine 调度，最大梯度范数 1.0，BF16 参数、FP32 归约，开启非重入完全重算。Hyper 的前向和反向预取深度均为 1，`comm_fusion=false`，`comm_fusion_vit=true`。运行环境使用 Torch 2.10.0、torch_npu 2.10.0.post2、CANN 9.2 和与之匹配的 HyperMulticore 预编译包。VeOmni 为 `4d09d107`，Hyper 基于 `9c9d83f6` 加内侧专家反向预取修改。

每组 3 轮，每轮 50 步。关闭 profiling，取第 11–50 步中每步最慢 rank 的间隔，再取步时中位数和三轮中位数。峰值显存为全部记录中的最大值。各组的逐 rank 输入 token 哈希和学习率一致。Torch 与 Hyper 部分组来自不同批次。

| 配置 | Expert FSDP | 第 1 轮 | 第 2 轮 | 第 3 轮 | 中位步时（s） | 峰值 allocated / reserved（GiB） |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Torch FSDP2＋原生 MoE | `Shard(1)` | 4.7946 | 4.7965 | 4.8174 | **4.7965** | 39.85 / 44.35 |
| Torch FSDP2＋MegaMoE | `Shard(1)` | 4.3149 | 4.3822 | 4.3278 | **4.3278** | 38.75 / 44.39 |
| Hyper FSDP＋原生 MoE | `Shard(1)` | 4.8648 | 4.8585 | 4.8777 | **4.8648** | 39.44 / 43.71 |
| Hyper FSDP＋MegaMoE | `Shard(1)` | 4.2187 | 4.1040 | 4.1510 | **4.1510** | 39.04 / 43.85 |
| Hyper FSDP＋原生 MoE | `Shard(0)` | 4.9891 | 4.7159 | 4.6779 | **4.7159** | 39.40 / 43.50 |
| Hyper FSDP＋MegaMoE | `Shard(0)` | 4.0311 | 4.0456 | 4.0382 | **4.0382** | 38.68 / 43.68 |

MegaMoE 下，Hyper expert FSDP 的 `Shard(0)` 中位步时为 **4.0382 s**，比同后端 `Shard(1)` 降低 2.72%，比 Torch FSDP2＋MegaMoE 降低 6.69%。三轮步时均低于 Hyper `Shard(1)` 的最快一轮。两套配置的逐 rank 输入 token 哈希和学习率一致。

原生 MoE 的 `Shard(0)` 三轮中有两轮快于 `Shard(1)`，第一轮更慢。其三轮中位步时比早先的 Torch 基线低 1.68%。所报收益取三轮中位值。

## 4. Profiling 归因

单独采集 rank 0 的第 20–21 步 CPU/NPU trace。下列通信时间是设备活动统计，正式性能数字来自无采集训练。

**ViT 通信融合。** 固定新版 Hyper FSDP＋MegaMoE，视觉塔融合开启后，视觉塔 FSDP 钩子内的 AllGather 从 1,323 次/步降到 111 次，ReduceScatter 从 333 次降到 28 次。两步采样的全步未掩盖 HCCL 从平均 527 ms 降到 261 ms。两次 trace 的输入和学习率一致。

**反向预取。** Hyper 将预取上一层权重的触发点从外层 decoder 移到内侧专家 FSDP 模块，让当前层先完成专家重算。对原生 MoE，两版都开 ViT 融合，旧版 4.8035 s/步，修复版 4.8648 s/步。旧版补跑一轮，修复版有三轮。两版的通信调用次数一致，采样中反向 16-rank AllGather 未掩盖时间由 84–86 ms 增至 235–245 ms。MegaMoE 的旧版与修复版采样另见历史实验，触发点变化不能直接换算成整步收益。 [反向预取实现](https://github.com/mindspore-ai/hyper-parallel/pull/1796)

**专家分片布局。** Hyper 的逐参数 AllGather 按 rank 连续写入。对 `Shard(1)`，各 rank 存同组专家的部分矩阵，收到的片段按 rank 连续排列，需要本地 `cat` 恢复每个完整专家。对 `Shard(0)`，各 rank 存连续的一段完整专家，AllGather 可以直接写入最终权重缓冲区，ReduceScatter 前也可以省掉非第 0 维的梯度重排。原生 MoE 的两步采样中，专家 FSDP 钩子内的 `aten::cat` 从 240 次/步降到 0，AllGather 和 ReduceScatter 的调用次数分别保持 1,574 和 721。

## 5. 精度对照

固定 Torch FSDP2，比较原生 `fused_npu` 与 `fused_hyper_megamoe`，开启确定性与梯度裁剪，各训练 200 步。16 rank 共 3,200 项配对记录的完整输入哈希与学习率一致。

![rank 0 的 200 步 loss、grad_norm 与差值](assets/megamoe_precision_rank0.png)

第 200 步 rank 0 的 MegaMoE − 原生差值为 loss **+1.61×10⁻⁸**、grad_norm **+2.42×10⁻⁶**。全程跨 rank 的最大绝对差分别为 **9.23×10⁻³** 和 **2.52**。这组对照覆盖 Torch FSDP2 下的 MegaMoE 数值表现，尚未设定数值验收阈值。
