# 等价训练加速题

[题目索引](README.md) · [GR00T 候选题](GR00T-DRAFT.md)

三个案例采用 ResearchBoost-Agent 仓库快照 `28706375`。下文的倍数均为题目目标，不能直接作为我们的目标或实验结果。

## T01 LLaVA

[原题](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/2870637555aad52eea1b228c61ef2e96f2996eb2/tasks/llava/GOAL.md) · [批次探针](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/2870637555aad52eea1b228c61ef2e96f2996eb2/tasks/llava/bench/loader_probe.py) · [计时器](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/2870637555aad52eea1b228c61ef2e96f2996eb2/tasks/llava/bench/timing.py) · [判题回归](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/2870637555aad52eea1b228c61ef2e96f2996eb2/tasks/llava/formulation/prep/judge_regression.py)

- **原题**。4 张 H20 上优化 LLaVA-1.5 7B 第二阶段全参数指令微调。第三版目标为 2.5 倍，保底值来自已有实验。任务书和评测规则分别管理。
- **判题**。对每个优化器步汇总所有卡的样本摘要，排序后比较并保留重复次数，允许不同卡承担不同样本。计时前预热 2 步，再测两个各 8 步的窗口。最终按基线、候选、基线的顺序独立运行。
- **我们借鉴**。同一次更新允许重新分卡的前提是数学语义不变。机器人数据还须校验 episode、相机、时序、动作、有效位和随机量的对应关系。只比样本 ID 无法发现图像错位。
- **应拦截**。样本 A、A、B 被换为 A、B、B，两者集合相同，重复次数不同。对投影层断开梯度也应判错。

## T02 Self-Forcing

[原题](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/2870637555aad52eea1b228c61ef2e96f2996eb2/tasks/self-forcing/interactive/GOAL.md) · [计时与更新计数](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/2870637555aad52eea1b228c61ef2e96f2996eb2/tasks/self-forcing/interactive/bench/timing.py)

- **原题**。2 张 H200 级别 GPU 上优化视频蒸馏，目标 3 倍、最低 2 倍。每 5 次迭代中有 1 次先更新生成器再更新 critic，其余 4 次仅更新 critic。
- **判题**。预热 10 次，两个计时窗口各 10 次，均覆盖两个完整周期。重复运行参考实现估计波动。随机退出、教师计算和 EMA 语义受约束。
- **我们借鉴**。先从训练入口确定真正的更新周期。GR00T 需覆盖一次完整梯度累积，WAM 需核查视频和动作分支的执行条件。不能把这个案例的五步周期套给其他模型。
- **应拦截**。只截取计算量较低的步，或漏掉周期内一次必要更新。

## T03 DMD2

[原题](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/2870637555aad52eea1b228c61ef2e96f2996eb2/tasks/dmd2/GOAL.md) · [冻结配方](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/2870637555aad52eea1b228c61ef2e96f2996eb2/tasks/dmd2/bench/recipe.py) · [计时器](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/2870637555aad52eea1b228c61ef2e96f2996eb2/tasks/dmd2/bench/timing.py)

- **原题**。4 张 H20 上优化 SDv1.5 蒸馏与 GAN 联合训练，目标 3 倍、最低 2 倍。固定每卡 32 个样本、512 × 512 分辨率和混合精度语义，生成器每 10 次迭代更新一次。
- **我们借鉴**。将模块的冻结范围、是否需要前向、梯度和更新频率分别登记。某个模块冻结，仍可能需要它提供条件输入。
- **应拦截**。用过期的条件特征替代当前输入，或总损失看似正常但一个应训练的分支不再更新。
