# 具身训练框架与 RSI

[方案设计](docs/DESIGN_NOTES.md) · [开发任务表](docs/IMPLEMENTATION_TASKS.md) · [整体架构方案](docs/EMBODIED_RSI.md) · [跨框架训练基准](docs/TRAINING_BENCHMARK.md) · [Fast-WAM 训练优化题与自测](benchmarks/infra/fastwam-training/instruction.md)

从 [WorldTrainer 入门](QUICKSTART.md) 运行 CPU 示例或检查本地资产。点击模型名查看权重、数据要求和复跑命令。跨框架结果见[模型解耦与性能复测](benchmarks/training/MODELING.md)、[训练基准](benchmarks/training/README.md)、[离线面板](benchmarks/training/EmbodiedBench.html)和 [DrivingSDK 对照](benchmarks/training/drivingsdk/README.md)。

| 模型 | 训练任务 | 参考实现 |
| --- | --- | --- |
| [GR00T N1.7](src/embodied/models/groot_n17/README.md) | LIBERO Spatial 动作策略 | Isaac-GR00T 回放、LeRobot 在线 |
| [π0.5](src/embodied/models/pi05/README.md) | LIBERO Spatial 动作策略 | OpenPI 回放、LeRobot 在线 |
| [Fast-WAM](src/embodied/models/fastwam/README.md) | LIBERO Spatial 视频与动作联合训练 | FastWAM |
| [OpenWAM-α](src/embodied/models/openwam_alpha/README.md) | OpenWAM-LIBERO 视频与动作联合训练 | OpenWAM |
| [Cosmos3-Edge Reasoner](src/embodied/models/cosmos3_reasoner_edge/README.md) | VideoPhy-2 视频问答 SFT，生成物理合理性评分 | NVIDIA Cosmos Framework |
| [Cosmos3-Nano Reasoner](src/embodied/models/cosmos3_reasoner_nano/README.md) | VideoPhy-2 视频问答 SFT，八卡 FSDP2 | [HF Qwen3-VL、NVIDIA 处理器与调度](benchmarks/training/VIDEO.md) |
| [Cosmos3-Edge Generator](src/embodied/models/cosmos3_generator_edge/README.md) | 独立文生视频训练与导出 | [Diffusers Cosmos3OmniPipeline](benchmarks/training/VIDEO.md) |
| [Cosmos3-Edge](src/embodied/models/cosmos3_edge/README.md) | OpenWAM-LIBERO 单系统联合训练 | OpenWAM |
| [Cosmos3-Nano](src/embodied/models/cosmos3_nano/README.md) | DROID 八卡联合训练 | [NVIDIA Cosmos Framework 独立对照](benchmarks/training/README.md#nano-standalone)，保留共享执行器记录 |

| 用途 | 版本与范围 |
| --- | --- |
| 新项目 | 在本目录内开发。首个 Hyper 基点为 [官方 master · 692b6f44](https://github.com/mindspore-ai/hyper-parallel/commit/692b6f442c46ae008adf9c2b1cfe0553561e2e02) |
| 旧实现对照 | [原分支快照 · c0746b1f](https://github.com/Cui-yshoho/hyper-parallel/tree/c0746b1fe0e789fffb1f2229ef300b24f0d5c243) 保留原配方、脚本、测试和提交历史。历史实验请在该版本查看，原命令对应旧仓库布局 |
| 通用 Infra 实验 | 按[开发边界与实验基准](AGENTS.md)分开提交 Hyper 和具身侧修改，记录配套版本 |

[全部文档](docs/README.md)包含实验记录、验收协议和历史调研。后续方案与任务表在这里更新，原分支无需同步维护。
