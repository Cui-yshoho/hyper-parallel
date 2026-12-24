# OpenWAM-α 训练流程与并行设计

[返回框架总体设计](../DESIGN_NOTES.md#数据处理与一致性检查) · [模型架构与原图](../DESIGN_NOTES.md#视频与动作联合训练的跨设备通信)

[HyperParallel 的 LIBERO 配方](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/openwam_alpha/recipes/libero.yaml#L92-L111)设置单次更新、全局批量 1、微批量 1、参数分片度 1。该配置用于验证训练流程，无法据此判断稳态吞吐或多卡扩展效率。以下分析沿一次训练更新展开，区分源码已确定的执行行为与需要实测的性能瓶颈。

## 1 双相机输入与联合损失计算

```mermaid
flowchart LR
    C["双相机视频"] --> W["轨迹窗口与组批"]
    A["动作与状态"] --> W
    W --> E["条件编码"]
    E --> M["联合前向"]
    M --> V["视频损失"]
    M --> L["动作损失"]
```

*图 1　OpenWAM-α 在 HyperParallel 中的训练数据流。两项损失由同一次模型前向返回。*

| 阶段 | 代码路径与执行行为 | 需要采集的证据 |
| --- | --- | --- |
| 轨迹读取 | [TrajectoryWindow](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/data/embodied/trajectory.py#L101-L105) 定义帧偏移，[数据集构建函数](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/data/embodied/dataset.py#L76-L90)按帧率换算时间戳，交由 LeRobot 读取 | 每路相机的实际源帧、有效请求数、可观测的解码量 |
| 微批组装 | [固定批量加载器](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/data/batching/build_dataloader.py#L404-L444)按批次供给样本，[DiTBatch](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/data/dit/wan_video.py#L565-L591)调用 `next(data_iterator)` | 各卡取数等待分布，以及等待与设备空闲区间的重合程度 |
| 条件编码 | [配方](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/openwam_alpha/recipes/libero.yaml#L38-L50)指定文本编码器与视频 VAE。[get_condition](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/components/modules/condition.py#L42-L65)在无梯度模式下调用原生组批与编码函数 | 编码器权重迁移时间、编码耗时、峰值显存 |
| 联合训练 | [ArchitectureTrainingModel.forward](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/components/modules/objective.py#L46-L59) 调用 OpenWAM 的 `compute_loss`，向训练端返回总损失和分项指标 | 视频与动作损失、两路梯度、参数增量及完整更新耗时 |

**取数等待与编码器迁移发生在不同阶段。** 当前配方启用 `offload: true`。每次条件编码前，框架将冻结的编码器移至训练设备，编码结束后移回 CPU。即使样本已全部预取，该路径仍会执行。仅凭设备空闲时间无法区分这两类开销。

<a name="视频帧与动作序列的时序校验"></a>
<a name="重叠窗口的数据复用"></a>

## 2 采样窗口与帧复用条件

配方指定 32 步动作，视频采样间隔为 4 步。以轨迹内部的起始位置 `t` 为例，动作索引为 `t … t+31`，每路相机的目标帧为 `t, t+4, …, t+32`。两路相机合计请求 18 帧。

下表使用[窗口初始化代码](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/data/embodied/trajectory.py#L45-L105)和[配方参数](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/openwam_alpha/recipes/libero.yaml#L68-L90)在 CPU 上独立运行帧偏移生成逻辑计算。两个窗口来自同一轨迹且均无补齐。相机不同的帧分别计数。

| 两窗口起点间隔 | 第二个窗口的单路目标帧偏移 | 每路相机的共同帧数 | 两路相机合计去重后请求数 |
| ---: | --- | ---: | ---: |
| 1 步 | 1、5、…、33 | 0 | 36 / 36 |
| 4 步 | 4、8、…、36 | 8 | 20 / 36 |
| 32 步 | 32、36、…、64 | 1 | 34 / 36 |
| 33 步 | 33、37、…、65 | 0 | 36 / 36 |

**当前配方的每个微批只有一个窗口，同批去重没有可合并的窗口对。** 跨批缓存的收益取决于同一读取进程能否在缓存有效期内再次访问相同源帧。起点间隔 4 步的算例仅说明最多可消除其中 16 次目标帧请求。压缩视频的实际解码量还受关键帧位置和解码器缓存影响。

拟按[数据处理专题的对照协议](DATA_PIPELINE.md)固定样本顺序，对比原始读取与相同内容的预制微批回放。两组均保留条件编码和完整参数更新。仅当回放显著缩短步时，且实际请求记录显示同一进程内存在重复访问时，才验证跨批缓存。缓存键包含数据版本、轨迹、相机、源帧和解码规格，随机增强在读取后独立执行。

[窗口变换](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/data/embodied/trajectory.py#L169-L211)按相机分别补齐尾帧，返回的 `video_mask` 取自第一路相机。若第二路提前结束，仅检查返回掩码可能遗漏差异。验收样本应包含两路有效长度不一致的轨迹，分别核对源帧和补齐位置，同时检查动作坐标表示、夹爪方向与有效动作掩码。

## 3 联合注意力的分片边界

HyperParallel 通过[模型加载配置](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/models/openwam_alpha/recipes/libero.yaml#L13-L18)调用 [OpenWAM 检查点加载器](https://github.com/OpenWAM-Official/OpenWAM/blob/74457862cd39f4f0147e99eced627931a5617ed1/openwam/train/utils/ckpt_model_loader.py#L240-L255)。实际架构与掩码模式应从加载后的配置核实。以下仅分析 `dual_system / joint_self_attn`，对应主报告图 9 中的双系统联合自注意力结构。

```mermaid
flowchart TB
    V["视频分支"] --> QV["视频 Q、K、V"]
    A["动作分支"] --> QA["动作 Q、K、V"]
    QV --> C["按视频、动作顺序拼接"]
    QA --> C
    C --> S["联合注意力 SDPA"]
    M["全局可见性掩码"] --> S
    S --> D["按视频序列长度拆分"]
    D --> VO["视频分支后处理"]
    D --> AO["动作分支后处理"]
```

*图 2　[OpenWAM 联合层的前向路径](https://github.com/OpenWAM-Official/OpenWAM/blob/74457862cd39f4f0147e99eced627931a5617ed1/openwam/model/architectures/dual_system/mot_driver.py#L224-L258)。两路投影独立执行，注意力只计算一次。*

**按分支分卡的限制。** 原生实现先检查两路查询张量的数据类型和所在设备，再分别拼接 Q、K、V。若视频分支和动作分支直接部署在不同设备，两路查询张量的设备检查将失败。独立部署需要额外设计前向特征交换和反向梯度传递，首轮实验保留两路投影在同一设备上的执行方式。与[主报告图 4 的 Praxis-1](../DESIGN_NOTES.md#异构子模型的分片与设备分配)相比，OpenWAM 需要在联合层汇合两路投影，不能仅按视频主干向动作专家传递中间特征的方式估算通信量。

**上下文并行的接入位置。** [OpenWAM 的混合注意力方法](https://github.com/OpenWAM-Official/OpenWAM/blob/74457862cd39f4f0147e99eced627931a5617ed1/openwam/model/architectures/dual_system/mot_driver.py#L133-L152)将拼接后的张量转换为 `[批量, 头数, 序列长度, 头维度]`，直接调用 SDPA。HyperParallel 的 [ContextParallel.apply](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/core/context_parallel/context_parallel.py#L499-L526)通过模块钩子接入。拟将该次 SDPA 调用封装为独立模块，保留原有两路投影、位置编码与输出拆分。单卡验证通过后，按[纯 Ulysses 模式](https://github.com/Cui-yshoho/hyper-parallel/blob/c0746b1fe0e789fffb1f2229ef300b24f0d5c243/hyper_parallel/core/context_parallel/context_parallel.py#L425-L448)测试序列分片。该模式要求注意力头数能被并行度整除，注意力计算前将序列分片转换为头分片，计算后执行逆向转换。

**掩码与序列顺序。** [联合层驱动程序](https://github.com/OpenWAM-Official/OpenWAM/blob/74457862cd39f4f0147e99eced627931a5617ed1/openwam/model/architectures/dual_system/mot_driver.py#L110-L131)按视频和动作长度生成布尔掩码。沿用该掩码时，分片必须保留全局顺序。例如两卡分别持有视频片段 V₀、V₁ 和动作片段 A₀、A₁。若各卡先拼接本地片段，再按卡号收集，将得到 `V₀ A₀ V₁ A₁`。原掩码和输出拆分要求 `V₀ V₁ A₀ A₁`。首轮验证采用全局序列连续切分，逐项核对查询行、键列及输出还原位置。该测试仅验证注意力层的分片正确性，端到端显存收益还需计入完整投影、全局掩码与通信缓冲区。

## 4 分阶段验证与回退条件

| 观测依据 | 单项对照 | 判定与回退 |
| --- | --- | --- |
| 设备等待样本，且同一读取进程重复访问源帧 | 固定样本顺序，比较原始读取与有界跨批缓存 | 比较实际解码量、取数等待 P95、主机内存与步时。若完整步时未显著缩短，保留原始读取 |
| 时间线显示编码器迁移占用关键路径 | 显存允许时，显式将冻结编码器常驻设备，对比现有逐批迁移 | 核对编码输出和峰值显存。关闭 `offload` 后需另行确认初始设备放置。显存不足时恢复逐批迁移 |
| 长序列下联合注意力限制可训练窗口或吞吐 | 单卡对照原生与封装实现。多卡固定设备数和全局批量，对比启用分片前后的完整更新 | 对照原掩码验证两路输出和反向梯度。记录各卡峰值显存、通信时间与最慢卡步时。等价性失败时恢复原生 SDPA |

对主报告图 9 中的 Isolated 模式，固定当前观测和动作输入，仅扰动未来视频的键和值，动作查询的注意力输出应保持不变。对 Mutual 模式，以相同扰动下的单卡输出和梯度作为参照，避免仅凭总损失接近判定等价。

各项实验单独改变一个因素。正式计时前固定样本清单、权重、随机状态、动作与视频噪声及更新次数。多卡运行核对全局样本覆盖，断点恢复后重放下一批并比较样本索引、损失和参数增量。按[验收协议](ACCEPTANCE.md)独立复测完整更新，分别报告显存容量变化与吞吐变化。

