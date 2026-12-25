# 具身训练框架与 Embodied Infra Bench

| 主文档 | 主要内容 |
| --- | --- |
| [**方案设计**](DESIGN_NOTES.md) | 已定稿的技术报告。介绍具身训练的特点、模型与数据生态、并行需求和 RSI 研究方向。 |
| [**开发任务表**](IMPLEMENTATION_TASKS.md) | 列出训练框架、模型、两类基准和公共工程的进展，单列 RSI 研究。 |
| [**跨框架训练基准**](TRAINING_BENCHMARK.md) | PT 与 SFT 的参考实现、统一配置、精度对照、性能测量和基线管理。 |
| [**整体架构方案**](EMBODIED_RSI.md) | 独立建仓的工程设计。含模型接入、双后端、公开仓与私有仓分工、Harbor 复用范围和独立验收。 |

[项目首页](../README.md) · [开发边界与实验基准](../AGENTS.md)

首版优先接入 GR00T N1.7 和 OpenWAM-α。开发范围与进展更新在任务表，接口和实现方式更新在架构方案。

<details>
<summary>训练记录与实验计划</summary>

- [实验进展与下一步](reference/STATUS.md)
- [Hyper 分支的模型配方、训练与评测记录](reference/hyper-embodied-training-plan.md)
- [GR00T N1.7 配方与验证记录](reference/groot-n17-recipe.md)
- [OpenWAM-α 训练流程与并行分析](reference/OPENWAM_CASE.md)

</details>

<details>
<summary>Embodied Infra Bench 题目与验收</summary>

- [基线与验收协议](reference/ACCEPTANCE.md)
- [题目参考库](reference/rsi-tasks/README.md) · [GR00T 候选题（待标定）](reference/rsi-tasks/GR00T-DRAFT.md)
- [研究问题与对照设计](reference/RESEARCH_QUESTIONS.md)

</details>

<details>
<summary>专题调研与参考资料</summary>

- [VLA 与 WAM 技术报告](reference/vla-wam-technical-report.md)
- [轨迹读取与数据处理专题](reference/DATA_PIPELINE.md)
- [模型、数据与训练架构图谱](reference/embodied-architectures.html)
- [论文与开源项目参考库](reference/REFERENCES.md)

</details>

<details>
<summary>历史方案与研究规划</summary>

以下资料保留早期方案、实验编号和决策依据。当前开发分工以页首的开发任务表为准。

- [早期六章方案](reference/DESIGN.md) · [研究总体计划](reference/MASTER_PLAN.md)
- [阶段路线图](reference/ROADMAP.md) · [研究工作包与实验编号](reference/TASKS.md)
- [研究决策记录](reference/DECISIONS.md)

</details>

<a name="多端协作"></a>
<details>
<summary>多端协作与实验交接</summary>

1. 在仓库根目录核对分支、提交和工作区。查看开发任务表、相关实验记录和最新 Issue 评论。没有新证据时沿用已有决定。
2. 一个 Issue 对应一个可检验的问题。标题用任务号和实验号，例如 `[B02][E01] 测量双相机窗口的实际解码等待`。多人分别使用独立分支或 worktree，运行前登记设备范围、预计结束时间和责任人，避免抢占同一组卡。
3. 发起实验前固定任务版本、基线、数据、评测程序和预算。实现端提交候选，独立复核端从干净工作区重放。优化端不改冻结的判题规则。写入评论和发布前遵循仓库权限及任务授权。
4. 交接时记录 SHA、环境、复现命令、证据索引、结论边界和下一步，格式见[训练方案第六章](reference/hyper-embodied-training-plan.md#六具身训练-rsi-研究计划)。不提交凭据、权重、内部路径或原始业务日志。
5. Issue 保存过程，任务表记录当前进度。reference/ 保留原分支的参考资料，历史编号和命令按对应版本理解。

```bash
git status -sb
git rev-parse HEAD
gh issue list -R Cui-yshoho/hyper-parallel --state open
# ISSUE 为实际题号
gh issue view "$ISSUE" -R Cui-yshoho/hyper-parallel --comments
```

</details>
