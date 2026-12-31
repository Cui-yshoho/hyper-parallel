# Cosmos3-Edge Reasoner 视频问答 SFT

[独立配方](../../recipes/cosmos3_reasoner_edge.yaml)使用 [NVIDIA VideoPhy-2 任务](https://github.com/NVIDIA/cosmos-framework/blob/b52271d822c7559a255a7874011e6a2e115735fc/docs/training.md#L125-L170)。输入一段视频和物理常识问题，模型自回归生成 1 到 5 的文本评分。训练目标是回答和结束标记的下一词交叉熵。视频只作为输入，不需要机器人轨迹、动作头、VAE 或仿真环境。

[Reasoner.forward](model.py) 将特征送入仓内视觉语言主干，按前一位置的 logits 与下一位置的标签计算交叉熵。条件和补齐标签为 `-100`，仅回答及结束符参与监督。SigLIP2 冻结，投影与语言模型参与更新。

## 资产与环境

在独立 Python 环境中安装本项目、Transformers、Hugging Face Hub、safetensors、einops、torchvision、PyAV 和 Pillow。仓内实现[SigLIP2 编码器和注意力](../modeling_siglip.py)、交替注意力与 MLP，复用 HF 图像嵌入、视频处理和多模态旋转位置编码。训练、续训与导出重载均无需 Cosmos Framework。实测使用 Python 3.12、Transformers 4.57.1、PyTorch 2.10、torch-npu 2.10.0.post7 和 CANN 9.1.0。与使用 Transformers 5 的其他配方分开安装。

将 [Cosmos3-Edge 原生快照](https://huggingface.co/nvidia/Cosmos3-Edge/tree/09e9b1216e26fbd0e7e3e8472b0b5e5953335c81) 放在 `$ASSET_ROOT/hf_weights/Cosmos3-Edge`。保留根目录的配置、分词器、处理器、对话模板和 `model.safetensors.index.json`，以及索引引用的 `transformer/` 和 `vision_encoder/` 权重。仅有 OpenWAM 训练所需的子目录无法加载 Reasoner。

使用[仓内数据准备脚本](../../../../benchmarks/training/prepare_videophy2.py)读取 [VideoPhy-2](https://huggingface.co/datasets/videophysics/videophy2_train)。配方的 `data.path` 指向含 `meta.json`、`media/` 和 `text/` 的训练集目录。每条对话引用一段 `video_0` 视频，助手回答使用默认的物理常识标注 `pc`。

```bash
# RAW contains videophy2_training.csv and videophy2_train.zip.
python -m benchmarks.training.prepare_videophy2 "$RAW" "$ASSET_ROOT/data/VideoPhy2/videophy2_train" --limit 100
embodied-train cosmos3_reasoner_edge --check
embodied-train cosmos3_reasoner_edge --steps 2 --export --output-dir outputs/reasoner-smoke
python -m embodied.evaluation.reload cosmos3_reasoner_edge outputs/reasoner-smoke/export
```

可用 `--set pretrained=/path/to/Cosmos3-Edge` 和 `--set data.path=/path/to/videophy2_train` 覆盖路径。`--check` 检查目录、快照类型、索引和文件存在性。正式启动时仓内加载器严格核对视觉、投影和语言层参数，读取样本时检查视频与回答。

## 训练与验证范围

- WorldTrainer 使用 PyAV 按官方规则取帧，目标每秒 2 帧，最多 32 帧。仓内处理器恢复 SigLIP 的图像块顺序，使用快照对话模板，只监督助手答案和结束标记。每个微批 1 条对话，长度上限 16,000 token，超长直接报错。
- 冻结视觉编码器，训练投影层、语言模型和输出头。使用 FP32 主权重、BF16 自动混合精度、SDPA 和语言模型激活重计算。
- [官方启动配置](https://github.com/NVIDIA/cosmos-framework/blob/b52271d822c7559a255a7874011e6a2e115735fc/examples/toml/sft_config/videophy2_sft_edge.toml)给出 AdamW 参数与学习率计划。默认累积 8 个微批，共 50 次更新，前 5 次预热，峰值学习率为 1e-6。短跑保留 50 步计划。延长训练时同步设置 `--steps 100 --set model_args.schedule_steps=100`。续训沿用原计划和原始快照，传入 `--resume` 和新的输出目录。
- `metrics.jsonl` 记录每步实际学习率、有效回答 token 数、损失和梯度范数。`--export` 输出可由 NVIDIA 的 `Cosmos3EdgeForConditionalGeneration.from_pretrained` 加载的 Hugging Face 权重与处理器文件。生成简短评分时，原生处理器的 `apply_chat_template` 使用 `add_generation_prompt=True` 和 `enable_thinking=False`，让前缀与训练对话一致。

单卡 NPU 已用 16 条真实训练视频完成两次更新、导出和重载。16 条回答标签均与标注相符，抽查两条训练视频可生成数字评分。另在全局 batch 1 下完成 [NVIDIA、DrivingSDK 和 WorldTrainer 三方对照](../../../../benchmarks/training/REASONER.md)。WorldTrainer 的 100 步复测与 NVIDIA 一致，首次偏差尚未定位。未验证留出集准确率、多卡吞吐或长期收敛。
