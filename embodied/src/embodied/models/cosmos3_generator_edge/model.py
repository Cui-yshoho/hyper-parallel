# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

"""Text-to-video flow matching on the Cosmos3-Edge generation pathway."""

import json
import shutil
from pathlib import Path

import torch
from torch import nn


def generation_parameter(name: str) -> bool:
    """Map the NVIDIA vision SFT trainable modules to Diffusers parameter names."""
    return (name.startswith(("proj_in.", "proj_out.", "time_embedder."))
            or "_moe_gen." in name
            or ".self_attn." in name and name.split(".")[-2] in {
                "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out", "norm_added_q", "norm_added_k",
                "k_norm_und_for_gen",
            })


def flow_pair(clean: torch.Tensor, noise: torch.Tensor, sigma: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Interpolate from clean latent to Gaussian noise and return the velocity target."""
    return torch.lerp(clean, noise, sigma), noise - clean


class CaptionedVideos:
    """Read contiguous RGB clips and preserve their source frame rate."""

    def __init__(self, root: Path, options: dict):
        self.root = root
        self.options = options
        with (root / "metadata.jsonl").open(encoding="utf-8") as manifest:
            self.rows = [json.loads(line) for line in manifest if line.strip()]
        if not self.rows or any(not row.get("video") or not row.get("caption", "").strip() for row in self.rows):
            raise ValueError("Expected video and nonempty caption in metadata.jsonl")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        import av
        from PIL import ImageOps

        row = self.rows[index]
        shape = self.options["width"], self.options["height"]
        frames = []
        with av.open(str(self.root / row["video"])) as source:
            stream = source.streams.video[0]
            fps = float(stream.average_rate or 0)
            for frame in source.decode(stream):
                image = ImageOps.fit(frame.to_image(), shape)
                frames.append(torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8).view(*shape[::-1], 3))
                if len(frames) == self.options["frames"]:
                    break
        if fps <= 0 or len(frames) != self.options["frames"]:
            raise ValueError(f"Invalid frame rate or incomplete clip: {row['video']}")
        video = torch.stack(frames).permute(3, 0, 1, 2).contiguous()
        return dict(video=video, caption=row["caption"], fps=fps)


class Generator(nn.Module):
    """Train only video generation weights, with the text pathway providing context."""

    def __init__(self, transformer: nn.Module):
        super().__init__()
        self.transformer = transformer
        for name, param in transformer.named_parameters():
            param.requires_grad_(generation_parameter(name))

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        """Regress latent velocity over every video element."""
        target = inputs["target"]
        with torch.autocast(target.device.type, dtype=torch.bfloat16):
            output = self.transformer(**inputs["packed"]).sample[0]
        if output.shape != target.shape:
            raise ValueError("Video prediction and target shapes differ")
        return nn.functional.mse_loss(output.float(), target.float()), {}


class Recipe:
    """Use the native Cosmos3 text template, latent normalization and multimodal positions."""

    count_name = "video_latent_elements"

    def __init__(self, cfg: dict, device: torch.device):
        from diffusers import Cosmos3OmniPipeline

        from ..modeling_cosmos3 import Cosmos3OmniTransformer

        self.device = device
        self.root = Path(cfg["pretrained"])
        self.dataset = CaptionedVideos(Path(cfg["data"]["path"]), cfg["model_args"])
        transformer = Cosmos3OmniTransformer.from_pretrained(
            self.root / "transformer", local_files_only=True, torch_dtype=torch.float32,
        )
        self.pipeline = Cosmos3OmniPipeline.from_pretrained(
            self.root, transformer=transformer, local_files_only=True, dtype=torch.float32,
        )
        self.pipeline.vae.eval().requires_grad_(False).to(device)
        transformer.enable_gradient_checkpointing()
        self.model = Generator(transformer).to(device).train()
        self.lr = cfg["model_args"]["lr"]

    @torch.no_grad()
    def batch(self, samples: list) -> tuple[dict, int]:
        """Encode a clean clip, then draw one flow time for all its latent tokens."""
        sample, = samples
        video = sample["video"].unsqueeze(0).to(self.device, dtype=torch.float32).div_(127.5).sub_(1)
        clean = self.pipeline._encode_video(video)
        ids, _ = self.pipeline.tokenize_prompt(sample["caption"], num_frames=video.shape[2],
                                               height=video.shape[3], width=video.shape[4], fps=sample["fps"])
        text = self.pipeline._prepare_text_segment(ids, self.device)
        vision = self.pipeline._prepare_vision_segment(
            clean, has_image_condition=False, mrope_offset=text["vision_start_temporal_offset"],
            vision_fps=sample["fps"], curr=text["und_len"], device=self.device,
        )
        sigma = torch.rand((), device=self.device)
        noisy, target = flow_pair(clean, torch.randn_like(clean), sigma)
        packed = {key: text[key] for key in ("input_ids", "text_indexes", "und_len")}
        packed.update({k: vision[k] for k in ("vision_token_shapes", "vision_sequence_indexes",
                                               "vision_mse_loss_indexes", "vision_noisy_frame_indexes")})
        packed.update(
            position_ids=torch.cat([text["text_mrope_ids"], vision["vision_mrope_ids"]], dim=1),
            sequence_length=text["und_len"] + vision["num_vision_tokens"], vision_tokens=[noisy],
            vision_timesteps=(sigma * 1000).expand(vision["num_noisy_vision_tokens"]).contiguous(),
        )
        return dict(packed=packed, target=target), target.numel()

    def optimizer(self, model: nn.Module) -> torch.optim.Optimizer:
        """Apply AdamW to the generation pathway only."""
        return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=self.lr,
                                 betas=(0.9, 0.95), eps=1e-6, weight_decay=0.0, foreach=False)

    def export(self, state: dict, path: Path, step: int) -> None:
        """Export the gathered weights and frozen components as a local Diffusers pipeline."""
        from safetensors.torch import save_file

        dest = path / "transformer"
        self.model.transformer.save_config(dest)
        weights = {key.removeprefix("transformer."): value for key, value in state.items()}
        save_file(weights, dest / "diffusion_pytorch_model.safetensors", metadata={"format": "pt"})
        shutil.copyfile(self.root / "model_index.json", path / "model_index.json")
        for name in ("text_tokenizer", "vae", "scheduler"):
            shutil.copytree(self.root / name, path / name)
