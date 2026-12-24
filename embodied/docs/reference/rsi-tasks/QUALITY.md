# 固定预算的模型质量题

[题目索引](README.md) · [等价加速题](INFRA.md)

## T04 AutoResearch

[原题](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/program.md) · [固定评测](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/prepare.py)

- **原题**。单 GPU 单次训练预算 5 分钟，启动和编译另计。允许修改训练文件中的网络、优化器和超参数，保持数据准备与验证函数固定。以验证集每字节比特数衡量质量，越低越好。
- **借鉴**。若允许改动作头结构，应预先规定总预算、验证任务、种子和模型选择方法。单次训练预算与 Agent 总搜索预算分别记录。
- **边界**。模型改变后不要求逐步梯度等价。任务质量、算力成本和稳定性需要单列，不能据此报告相同训练语义的系统加速。

## T05 NanoGPT

[原题](https://github.com/scaleapi/rsi-benchmark/blob/a7c98366fae813151ea5bf70065f978d68447daa/samples/nano-gpt-data-curation/instruction.md) · [独立评测入口](https://github.com/scaleapi/rsi-benchmark/blob/a7c98366fae813151ea5bf70065f978d68447daa/samples/nano-gpt-data-curation/tests/test.sh)

- **原题**。从约 2 亿个 Token 的语料池中选择文档，训练预算为 1200 万 Token，评测端训练模型并测量留出集困惑度。选择结果须满足 ID 合法、不重复、语料足量等条件。
- **借鉴**。可另设机器人轨迹筛选题。按 episode 隔离训练和测试，固定有效动作预算和训练器，比较随机选择、人工规则与 Agent 方案。按任务和种子报告样本量与成功率。
- **边界**。重排物理读取后还原原批次可以做 Infra 对照。改变哪些轨迹参与训练属于本类质量题，必须单独编号，防止相邻窗口跨训练集和测试集泄漏。
