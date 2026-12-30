# GR00T N1.7

先读[入门](../../../../QUICKSTART.md)。对照 [LeRobot b07adcc5](https://github.com/huggingface/lerobot/tree/b07adcc5e3ce42c26a248236dbb3571f84c28c43/src/lerobot/policies/groot) 的建模、配置和处理器。训练语义和 LIBERO 适配参考原项目 c0746b1f 的 GR00T 配方、smoke_groot_n17.py 与 evaluation/lerobot.py。

准备 [GR00T-N1.7-3B](https://huggingface.co/nvidia/GR00T-N1.7-3B) 原始权重、对应的 Cosmos-Reason2-2B 处理器，以及本地 [LIBERO LeRobot v3](https://huggingface.co/datasets/nvidia/LIBERO_LeRobot_v3) 的 libero_spatial 子目录。不要用已导出的 LeRobot 微调目录替换原始权重。候选端直接构建仓内网络和处理器，LeRobot Policy 仅在参考端使用。

从项目根目录执行 `python examples/groot_n17/train.py --output-dir outputs/groot-check`。检查第一条数据的 episode、frame 和 action_mask。原始 LIBERO 动作为 7 维控制指令，预处理后按批次、时间和坐标维排列。模型使用原生 BF16 autocast，冻结视觉和语言主干，训练投影、动作模块及上游配置允许的参数。按有效坐标数加权各微批的动作均值。原生 AdamW 对偏置与归一化参数免衰减。

首个样本应有有效监督，loss 和梯度范数有限。在本次 Spatial 数据上样本 0 有 280 个有效坐标。核对 summary 中可训练参数更新与冻结参数抽检，再在独立进程重载导出策略。共享词嵌入必须保留权重绑定，禁止通过关闭严格加载绕过错误。
