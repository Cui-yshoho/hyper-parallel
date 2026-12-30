# π0.5 · LIBERO Spatial

从 [WorldTrainer 入门](../../../../QUICKSTART.md) 准备环境。在 embodied 目录运行 `python examples/pi05/train.py --output-dir outputs/pi05-check`。参考旧分支 c0746b1f 的 π0.5 配方和 [LeRobot b07adcc5](https://github.com/huggingface/lerobot/tree/b07adcc5e3ce42c26a248236dbb3571f84c28c43/src/lerobot/policies/pi05)。

- 使用 `pi05_libero_base` 的 OpenPI 格式权重和对应的 PaliGemma 分词器。初始加载经原生键名转换，导出后直接严格加载 LeRobot 键。两条路径都要保持词嵌入绑定。
- 使用 LIBERO Spatial v3 训练集的 `meta/pi05_stats.json`，动作和状态需要 q01、q99 分位数。先把 wrist_image 映射为 image2，再经过原生归一化、状态离散化和分词。新导出目录保留处理器配置、统计和分词器，重载按导出配置解析。
- FP32 冻结 PaliGemma，训练动作专家及投影。原生均值包含末端重复动作，计数为样本数乘以 50。离线预测对照需排除补齐步。不要把此计数与 GR00T 的有效动作坐标数混用。
- 测试应覆盖两路图像、冻结范围、同后端续训、导出和离线预测。运行 `python -m embodied.evaluation.predict pi05 outputs/pi05/export --index 96`，首条轨迹的该窗口有 14 步真实动作。闭环另用 `python -m embodied.evaluation.libero --model pi05 --policy-dir outputs/pi05/export --task-ids 0 --output outputs/pi05/libero.json`，需另行安装仿真环境。
