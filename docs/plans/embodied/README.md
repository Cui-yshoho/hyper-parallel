# EmbodiedInfraRSI · 具身训练系统研究

我们想知道，面对新的机器人模型，Agent 能否用更少的实验找到可信的训练加速方法。先定位实际瓶颈，再验证方法，最后检验经验能否迁移。

**定稿方案**　[具身训练技术对照与实验设计](DESIGN_NOTES.md) · 训练需求、模型与数据生态、HyperParallel 框架设计、RSI 与 Benchmark 设计。

**独立建仓草案**　[具身训练框架与自主优化系统设计](EMBODIED_RSI.md) · AI 入口、RSI Pipeline、HyperInfraRSI 复用范围、评测题和交付件。

**开发分工**　[独立建仓开发任务表](IMPLEMENTATION_TASKS.md) · 按子模块查看工作内容、完成标志和首轮并行安排。

**实验安排**　[已完成的工作与后续实验计划](STATUS.md) · [早期六章方案](DESIGN.md)

**当前优先项**　[基线与验收协议](ACCEPTANCE.md) · 确认 GR00T 能学到可用策略后，按等价训练吞吐加速比计分。

**出题与判题**　[RSI 题目参考库](rsi-tasks/README.md) · [GR00T 待标定草案](rsi-tasks/GR00T-DRAFT.md)

**首个专题**　[B-02 数据处理专题](DATA_PIPELINE.md) · 从一条机器人轨迹到分布式训练，对照 LeRobot Reader、Official Reader 和 Hyper Reader。

**首次阅读**　[总体计划](MASTER_PLAN.md) → [研究问题](RESEARCH_QUESTIONS.md) → [路线图](ROADMAP.md)

**换机器或接手任务**　[当前进度](STATUS.md) → [任务清单](TASKS.md) → [动态参考库](REFERENCES.md) → [决策记录](DECISIONS.md)

| 想了解什么 | 从哪里开始 |
|---|---|
| 机器人如何从图像和指令生成动作？为什么还要预测视频？ | [VLA 与 WAM 技术报告](vla-wam-technical-report.md) |
| 分支已经接入哪些模型，如何训练、导出和评测？ | [训练方案与首批实验](hyper-embodied-training-plan.md) · [GR00T 配方](groot-n17-recipe.md) |
| 如何区别一次加速与持续改进？ | [研究问题与对照设计](RESEARCH_QUESTIONS.md) |
| 出现新模型、新框架或新论文，是否值得马上复现？ | [参考资料优先级与更新规则](REFERENCES.md) |

## 多端协作

1. 在仓库根目录核对分支、提交和工作区。读本目录的 STATUS、相关任务和最新 Issue 评论。没有新证据时沿用已有决定。
2. 一个 Issue 对应一个可检验的问题。标题用任务号和实验号，例如 `[B02][E01] 测量双相机窗口的实际解码等待`。多人分别使用独立分支或 worktree，运行前登记设备范围、预计结束时间和责任人，避免抢占同一组卡。
3. 发起实验前固定任务版本、基线、数据、评测程序和预算。实现端提交候选，独立复核端从干净工作区重放。优化端不改冻结的判题规则。写入评论和发布前遵循仓库权限及任务授权。
4. 交接时记录 SHA、环境、复现命令、证据索引、结论边界和下一步，格式见[训练方案第六章](hyper-embodied-training-plan.md#六具身训练-rsi-研究计划)。不提交凭据、权重、内部路径或原始业务日志。
5. Issue 保存过程，STATUS 只记录当前状态。改方向写 DECISIONS，新增来源或改变优先级写 REFERENCES。经过复核的结论进入报告和论文。未推送的本地会话不会跨机器同步。

```bash
git status -sb
git rev-parse HEAD
gh issue list -R Cui-yshoho/hyper-parallel --state open
# ISSUE 为实际题号
gh issue view "$ISSUE" -R Cui-yshoho/hyper-parallel --comments
```
