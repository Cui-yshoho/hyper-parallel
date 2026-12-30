# OpenWAM-α

先读[入门](../../../../QUICKSTART.md)。参考 [OpenWAM 74457862](https://github.com/OpenWAM-Official/OpenWAM/tree/74457862cd39f4f0147e99eced627931a5617ed1) 的 ckpt_model_loader、architectures/base.py 和 optimizer_groups。相机画布与轨迹投影从旧项目 c0746b1f 的 data/embodied 提取。保持两路图像与运动窗口一致。

训练使用仓内 `alpha.py`、`flow.py` 和共享的 `../wan/`。动作分支的 Q/K 归一化保留两次 FP32 转换，使反向传播按原顺序舍入。检查点与导出均保留原始 VAE 参数名。

使用官方 OpenWAM-Alpha-Pretrain-Foundation-Model 自包含目录及转换后的 OpenWAM-LIBERO。数据必须带可信的 meta/libero_normalization_stats.npy 和 meta/conversion.json。前者包含 NumPy 对象，只允许读取可信来源。普通 7 维 LIBERO 轨迹无法直接代替 native_delta_eef10。夹爪范围从闭合 −1 到张开 +1。

从项目根目录执行 `python examples/openwam_alpha/train.py --output-dir outputs/openwam-check`。从锚点开始，两路相机各取 0、4、…、32 共 9 帧，拼成 384 × 320 的画布。32 步动作投影到 80 维，前 10 维存放原生动作，保留帧和动作掩码。冻结文本编码器与 VAE，在线编码后卸载。联合前向使用原生视频和动作目标，按样本平均，日志分量已含权重。

检查视频与动作损失、有效窗口、梯度范数和参数抽检。新增优化先保持数据和噪声一致，对照分项与总损失，再比较梯度、更新和续训。双卡 Torch 在昇腾上对超大分片缓冲区使用逐卡打包，修改后应复核未分片的梯度参考。重载导出目录只检验模型权重，闭环部署另需官方策略服务。
