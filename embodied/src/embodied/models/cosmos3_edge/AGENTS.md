# Cosmos3-Edge

先读[入门](../../../../QUICKSTART.md)。使用 [NVIDIA Cosmos3-Edge](https://huggingface.co/nvidia/Cosmos3-Edge/tree/09e9b1216e26fbd0e7e3e8472b0b5e5953335c81) 和 [OpenWAM 74457862 单系统配置](https://github.com/OpenWAM-Official/OpenWAM/tree/74457862cd39f4f0147e99eced627931a5617ed1/configs/model)。使用仓内 `backbone.py` 和 Diffusers `6ad35739`，仅参考端需要 OpenWAM。在 `hf_weights/Cosmos3-Edge/` 下准备 `transformer/`、`vae/` 和 `text_tokenizer/`。保持参考端 Diffusers 0.37.0 的 VAE 归一化精度。

沿用 [OpenWAM-LIBERO 数据约束](../openwam_alpha/AGENTS.md)，每个窗口取 9 帧双相机画布、初始状态及 32 步动作。单系统架构将动作与视频送入同一生成主干。保留上游默认提示模板和时间编码。理解分支与 VAE 冻结，VAE 按 FP32 归一化 RGB 后转为 BF16。时间投影层保留 FP32，FSDP2 单独包装这一层，其余可训练参数使用 BF16。

从项目根目录执行以下命令，使用新的输出目录。导出包含模型、配置、分词器、动作转换与归一化描述。检查重载、分项损失、输入掩码、梯度和更新。闭环控制需要另行验证。

```bash
embodied-train cosmos3_edge --check
embodied-train cosmos3_edge --steps 1 --export --output-dir outputs/cosmos3-check
python -m embodied.evaluation.reload cosmos3_edge outputs/cosmos3-check/export
python -m benchmarks.training.suite --models cosmos3_edge --track native --output outputs/cosmos3-native
```
