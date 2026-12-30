# Fast-WAM · LIBERO Spatial

先读 [WorldTrainer 入门](../../../../QUICKSTART.md)。参考旧分支 c0746b1f 的视频动作处理器与 [FastWAM 7faa7110](https://github.com/yuantianyuan01/FastWAM/tree/7faa71108368fbb3b6885649f112af607427a2d4)。项目自带 [LIBERO 配置](libero.yaml)，训练和导出不能导入 FastWAM。原实现只供独立参考进程使用，沿用其权重键和 [MIT 许可](LICENSE.FastWAM)。只加载可信的本地模型和配置。

- 在 embodied 目录运行 `python examples/fastwam/train.py --output-dir outputs/fastwam-check`。使用完整的双相机 LIBERO 检查点及配套统计。Wan2.2 目录提供 VAE、UMT5 编码器和分词器，两个专家和状态投影都从 FastWAM 权重严格恢复。
- 本配方使用 NVIDIA LIBERO Spatial LeRobot v3。两路相机为 image、wrist_image，动作 7 维，夹爪 0 闭合、1 张开，状态 8 维。每个窗口读取 33 步状态和 32 步动作，按 0、4、…、32 取 9 帧。本地处理器按原始配方缩放两路画面，各为 224 × 224，横向拼成 224 × 448。保留动作与视频补齐掩码。
- 用 [双专家网络](dit.py)和[联合流匹配损失](policy.py)做视频和动作联合训练。默认在 CPU 保留冻结文本权重，每个微批在线编码后释放设备副本。设置 `resident_encoders=[text_encoder]` 可让文本权重常驻设备。VAE 使用 Diffusers AutoencoderKLWan。比较冻结参数摘要时按原始 Wan 键名一一映射。冻结编码器不进入分片和检查点，因此通用参数抽检的 frozen_probes 为 0。共享专家只在 mot 下注册一次。昇腾上用实虚部拼接三轴旋转位置编码。此版本的 MoT 不支持上游配置里的梯度检查点开关。
- 使用 BF16 参数和 PyTorch AdamW 状态。旧 Hyper 配方中的 FP32 主权重路径未迁移。导出目录保存 policy.pt、config.yaml 和 dataset_stats.json，重载时通过 ASSET_ROOT 或 --wan-path 指定原 Wan 编码器。
- 运行 `python -m embodied.evaluation.predict fastwam outputs/fastwam/export --index 96`。预测仅使用首帧、当前状态和任务文本。确认输出为 32 × 7，按原生逆归一化后只统计有效步。
