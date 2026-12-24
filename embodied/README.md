# 具身训练框架与 RSI

[方案设计](docs/DESIGN_NOTES.md) · [开发任务表](docs/IMPLEMENTATION_TASKS.md) · [整体架构方案](docs/EMBODIED_RSI.md) · [跨框架训练基准](docs/TRAINING_BENCHMARK.md)

这里是独立具身训练项目的开发目录，暂用 `embodied` 作为目录名。已接入 GR00T N1.7、π0.5、OpenWAM-α 和 Fast-WAM。参见 [WorldTrainer 入门](QUICKSTART.md)，可从 CPU 示例开始，或使用真实资产进行单卡及双卡训练。

| 用途 | 版本与范围 |
| --- | --- |
| 新项目 | 在本目录内开发。首个 Hyper 基点为 [官方 master · 692b6f44](https://github.com/mindspore-ai/hyper-parallel/commit/692b6f442c46ae008adf9c2b1cfe0553561e2e02) |
| 旧实现对照 | [原分支快照 · c0746b1f](https://github.com/Cui-yshoho/hyper-parallel/tree/c0746b1fe0e789fffb1f2229ef300b24f0d5c243) 保留原配方、脚本、测试和提交历史。历史实验请在该版本查看，原命令对应旧仓库布局 |
| 通用 Infra 实验 | 按[开发边界与实验基准](AGENTS.md)分开提交 Hyper 和具身侧修改，记录配套版本 |

[全部文档](docs/README.md)包含实验记录、验收协议和历史调研。后续方案与任务表在这里更新，原分支无需同步维护。
