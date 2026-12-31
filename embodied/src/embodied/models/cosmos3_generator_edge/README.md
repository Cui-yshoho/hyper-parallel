# Cosmos3-Edge Generator 文生视频训练

[独立配方](../../recipes/cosmos3_generator_edge.yaml)学习根据文本描述生成视频。每个样本只需要一段视频及其描述。视频问答训练见 [Reasoner](../cosmos3_reasoner_edge/README.md)。

[Generator.forward](model.py) 调用与 Edge WAM 共享的[仓内 Transformer](../modeling_cosmos3.py)，按全部视频潜变量计算速度均方误差。冻结 VAE 和文本路径，更新生成分支。[训练复测](../../../../benchmarks/training/README.md#modeling)记录对照范围和计时。

## 模型和数据

使用 [Cosmos3-Edge 09e9b121](https://huggingface.co/nvidia/Cosmos3-Edge/tree/09e9b1216e26fbd0e7e3e8472b0b5e5953335c81) 的 `model_index.json`、`transformer/`、`vae/`、`text_tokenizer/` 和 `scheduler/`。独立环境实测使用 PyTorch 2.10、torch-npu 2.10.0.post7、Transformers 5.22.2、PyAV、Pillow 和 [Diffusers 6ad35739](https://github.com/huggingface/diffusers/tree/6ad357395d936c4d27347463f938cdbb400a6e59)。配方依赖该版本的 `Cosmos3OmniPipeline` 及其视频编码和位置构造接口。与 Reasoner 使用不同的 Transformers 环境。

数据根目录的 `metadata.jsonl` 每行给出视频相对路径与非空描述，例如

```json
{"video":"media/clip.mp4","caption":"A blue ball rolls across a wooden table."}
```

默认从首帧开始按原帧率连续解码 9 帧，居中裁剪并缩放为 192 × 320。帧数至少为 5 且满足 4k+1，高宽均为 32 的倍数。可复用[数据准备脚本](../../../../benchmarks/training/prepare_videophy2.py)生成的 `metadata.jsonl`，该任务仅读取原始描述 `caption` 和视频。

## 运行与检查

在 `embodied/` 下执行。使用单卡，每个微批一段视频。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
videos="$ASSET_ROOT/data/VideoPhy2/generator16"
embodied-train cosmos3_generator_edge --set data.path="$videos" --check
embodied-train cosmos3_generator_edge --set data.path="$videos" \
    --steps 2 --export --output-dir outputs/video-smoke
```

VAE 和语言理解分支冻结。训练视频投影、时间编码、生成分支的注意力与前馈网络及相关归一化层。将 VAE 归一化后的干净潜变量记为 x，采样标准高斯噪声 ε 和均匀时间 t。以 (1−t)x+tε 为输入，预测 ε−x，按视频潜变量元素计算均方误差。优化器使用 AdamW，学习率 1e-5，betas 为 (0.9, 0.95)，eps 为 1e-6，梯度裁剪 0.1。

2026-12-30 用 VideoPhy-2 的两段真实视频完成两次更新，损失分别为 0.425185 和 0.611998，峰值约 31.22 GiB。生成分支权重发生变化，8 个冻结探针不变。导出的完整 Diffusers 流水线已重载并生成 9 帧有限、非恒定输出。复查方法如下。

```python
import torch
import torch_npu
from diffusers import Cosmos3OmniPipeline

pipe = Cosmos3OmniPipeline.from_pretrained(
    "outputs/video-smoke/export", local_files_only=True, dtype=torch.float32
).to("npu:0")
torch.manual_seed(42)
with torch.inference_mode():
    video = pipe(prompt="A blue ball rolls across a wooden table.", height=192, width=320,
                 num_frames=9, fps=8.0, num_inference_steps=2, guidance_scale=1.0, output_type="pt")[0]
assert video.shape == (9, 3, 192, 320) and video.isfinite().all() and video.max() > video.min()
```

另见 [Diffusers 100 步对照和三轮性能实测](../../../../benchmarks/training/VIDEO.md)。独立环境下还验证了从第 1 步恢复至第 2 步、导出重载与 9 帧采样。尚未验证生成质量、长程收敛或 NVIDIA 原生训练轨迹等价性。
