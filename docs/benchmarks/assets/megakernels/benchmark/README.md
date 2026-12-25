# VeOmni × HyperMulticore A3 测试基准

本目录独立于训练代码。复现时使用干净的结果目录，运行脚本只读模型和已有数据。保留训练器配置、各 rank 的 CSV 和 HotReplica 提交计数。实测附件见上一级目录的 `results`。

## 环境

准备 VeOmni Ascend 训练环境。当前版本为 Python 3.12、PyTorch 2.10.0、torch-npu 2.10.0.post7、CANN 9.2.0、Transformers 5.27.0、HyperParallel f5700466 和 hyper-multicore 0.5.0。多模态训练还需要可用的 torchcodec、FFmpeg 和 FLA NPU 后端。先加载 CANN，再加载 HyperMulticore 的环境脚本。

```bash
export VEOMNI_ROOT=/absolute/path/to/VeOmni-hmc-a3
export BENCH_DATA=/absolute/path/to/benchmark-data
source /path/to/cann/set_env.sh
python -m pip install hyper-multicore==0.5.0
source "$(command -v hyper_multicore_set_env.bash)"
cd /absolute/path/to/benchmark
```

若使用代码补丁，从 VeOmni 基线 `18973f40` 创建分支，在仓库根目录执行 `git apply --check /path/to/veomni.patch` 后再执行 `git apply /path/to/veomni.patch`。已切换到开发分支时无需应用补丁。

## 1. 算子与两层模型

```bash
bash ops.sh
# 可选的 CANN 对照，需加载与当前 CANN 匹配的 Python 包
export PYTHONPATH="$ASCEND_HOME_PATH/python/site-packages:${PYTHONPATH:-}"
CARDS=0 CANN_COMPARE=1 bash run.sh "$PWD/v41.py"
```

- `v41.py` 使用 V4.1 的实际路由器和 mHC 模块。分别比较文本和图文路由，排序对齐专家 ID 后检查路由权重，使用相同上游梯度检验前向和反向。默认 8192 tokens，可用 TOKENS 选择其他长度。
- `experts.py` 使用 4 个 rank。先在 Qwen3.5 专家尺寸上把请求集中给一个 rank 的专家，再在 DeepSeek-V4.1 专家尺寸上按相同随机路由对照裁剪。输入、路由权重和专家参数可求导，比较全 EP 组的相对 L2 误差。HotReplica 统计属于偏载场景。
- `stack.py` 使用 2 个 rank、两层缩小的 V4.1 Backbone、相同的随机权重与严格 state_dict 加载，检查不同算子组合及固定专家集合的诊断分支。固定路由仅用于归因。该测试不使用发布权重。
- `track.py` 只在基准内记录 HyperMulticore 0.5.0 运行时的 Host 计数，不从 NPU 回读张量。其他版本需核对计数接口。
- NPU 测试使用前 4 个逻辑设备，请确保空闲。所有时间均包含对应实现的前向和反向。重跑算子脚本前先备份已有 results 下的同名 JSON。

## 2. Qwen3.5 整模训练

`BENCH_DATA/model` 指向 Qwen3.5-35B-A3B 的 Hugging Face 权重。性能集位于 `real_vlm`，精度集位于 `precision_vlm_3200`。随附数据清单记录每个 Parquet 分片的行数和 SHA-256，未分发权重和数据内容。

已有上述数据时直接运行配对命令。需要重新制备时，设置 `SOURCE_DATA` 指向含 `veomni_multimodal/llava_video_small/data.jsonl`、`llava-en-zh-2k/llava_2k_local.json`、`tulu-3-sft-mixture/data/*.parquet` 的目录，确保图片和视频路径可读，在新数据目录中运行 `python prepare_perf.py`、`python prepare_precision.py`。数据版本、分片顺序及视频解码环境影响字节级复现。两组实现必须共用同一份数据。

```bash
bash pair.sh perf hyper_fsdp2
bash pair.sh perf fsdp2
bash pair.sh precision hyper_fsdp2
```

每次整模运行使用 16 个逻辑设备，EP=4。脚本等待本机 8 个物理设备空闲，依次执行 base 与 hot，跳过已有 success 标记的目录。若需重跑一对，请移走这对结果，避免跨版本混用。精度组单独启用严格确定性和完整输入哈希。比较失败时检查 train.log、resolved_config.yaml 和 metrics_rank*.csv。

## 3. 汇总与复核

```bash
python compare.py perf hyper_fsdp2
python compare.py perf fsdp2
python compare.py precision hyper_fsdp2
```

按 rank 和 step 校验行数、输入哈希、长度、学习率和有限值。步时取同一步的最慢 rank。精度曲线按 16 个 rank 的日志均值绘制，最大绝对差从未舍入的逐 rank 记录计算。绘图脚本可在汇总后离线使用。

完成上述各组后，在本目录执行 `python charts.py results` 生成算子对比图和 200 步精度曲线，依赖 NumPy 和 Matplotlib。使用 `python validate.py` 复核交付结果中的行数、时间统计及精度阈值。该脚本对这次实验中的逐步相等和路由结果做回归检查，其他硬件或数据应另设验收阈值。若复核压缩包里的已有数据，从上一级目录执行 `python benchmark/charts.py results`、`python benchmark/validate.py`。

## 4. 两层消融与专家负载

在加载 CANN 算子包后执行 `CANN_COMPARE=1 bash ops.sh`，额外运行三组两层对照。常规复现使用 `MHC_REFERENCE=cann`，融合组选择 `mhc_implementation: fused_hyper_megamhc`。为单独考察残差更新的影响，`eager` 和 `norm` 组仅在测试脚本内单独挂载融合算子。`post` 仅更改 mHC，`norm` 仅更改 RMSNorm，`cann` 同时更改两项。CANN 9.2.0 下 pre_mix 使用 eager。

在已激活的 HyperMulticore 环境中，执行 `python replay.py` 回放随附的专家计数。执行 `python replay.py /path/to/route_histograms --cores 24` 可离线检查 Qwen3.5 的路由负载。输入为 16 个 `route_<rank>.json`，每个文件的 `samples` 字段按步和层保存 256 个专家的 token 计数。按连续 4 个 rank 分组。回放仅计算规划结果，实际副本提交次数以训练日志为准。
