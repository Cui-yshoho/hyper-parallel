# T06 · Ultrafast-Bench 单请求解码优化

[题目索引](README.md) · [项目资料 R05](../REFERENCES.md) · [研究问题 RQ2](../RESEARCH_QUESTIONS.md)

外部推理题 · P0（判题设计） · 2026-12-18 已核代码，未在本项目复现。上游快照 [386cc8265c](https://github.com/ultrafast-bench/ultrafast-bench/tree/386cc8265c97b4a910caaf94bc313f7ede6aea7a)。

## 解题端拿到什么

[题面](https://github.com/ultrafast-bench/ultrafast-bench/blob/386cc8265c97b4a910caaf94bc313f7ede6aea7a/tasks/dpsk-v41f-single-stream-decode/instruction.md)给出能运行的 DeepSeek-V4.1-Flash 推理引擎。4 张 GPU、TP=4、批量为 1，智能体有 8 小时优化完整一轮推测解码。上下文分为 1K、8K、32K、128K 四档，预填充不计时。

| 固定 | 开放 |
|---|---|
| 运行时、计算块顺序、输入输出、权重归属与同步点 | 计算块内部实现、定制内核及构建脚本 |
| 原始权重和内存限额 | 在指定接口内无损重排权重、声明工作区 |

智能体能使用公开测试和性能分析工具。提交代码并在 `NOTES.md` 记录决策依据。这里考察的是给定运行时下的局部重写能力，无法据此推断从零生成完整引擎的能力。

## 评测端如何独立判分

1. [验证入口](https://github.com/ultrafast-bench/ultrafast-bench/blob/386cc8265c97b4a910caaf94bc313f7ede6aea7a/tasks/dpsk-v41f-single-stream-decode/tests/test.sh)在独立环境中重建候选，恢复受保护文件，执行合规与数值检查。计时由评测端掌握。
2. [计分实现](https://github.com/ultrafast-bench/ultrafast-bench/blob/386cc8265c97b4a910caaf94bc313f7ede6aea7a/tasks/dpsk-v41f-single-stream-decode/tests/score.py)以各档基线轮时除以候选轮时，再取几何平均。检查失败或所需计时不完整时得零分。
3. 公开模式按公开集评分。挂载隐藏集时，公开与隐藏计时均须完整，最终分数取隐藏集加速比。公开自测不能替代官方隐藏评测。

## 对具身训练判题的启发

建议在 E02 增加一组边界测试，先允许读取器内部重排并恢复交付顺序，再分别注入错帧、少一路相机和漏更新。独立评测端应接受等价重排，拒绝后三种改动，并从可信副本恢复被改写的计时脚本。记录误拒与漏判。

推理题只计解码。具身训练仍按[验收协议](../ACCEPTANCE.md)计入取数、前反向、梯度同步及更新，精度与策略效果继续作为准入条件。下次复核上游计时或隐藏集规则是否变化。
