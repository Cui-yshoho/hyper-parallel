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

"""Compare Cosmos3 video training in Diffusers, DrivingSDK and WorldTrainer."""

import hashlib
import json
from pathlib import Path
import subprocess
import time

import torch
from torch import nn

from embodied.checkpoint import descriptor_hashes
from embodied.distributed.backend import Backend
from embodied.models.registry import get_model
from embodied.trainer import WorldTrainer

from .reasoner import digest, source_info
from .video_pair import controls, parse_args, record

MODEL = "cosmos3_generator_edge"
DIFFUSERS = "6ad357395d936c4d27347463f938cdbb400a6e59"


def candidate_source():
    """Bind the measured code to the training loop and recipe."""
    import embodied

    root = Path(embodied.__file__).resolve().parent
    fingerprint = hashlib.sha256()
    for path in ("trainer.py", "models/modeling_cosmos3.py", f"models/{MODEL}/model.py"):
        fingerprint.update((root / path).read_bytes())
    return fingerprint.hexdigest()


class Reference:
    """Use Diffusers components directly under the same video SFT recipe."""

    def __init__(self, cfg, device):
        from diffusers import Cosmos3OmniPipeline

        self.device = device
        self.root = Path(cfg["data"]["path"])
        self.pipe = Cosmos3OmniPipeline.from_pretrained(cfg["pretrained"], local_files_only=True, dtype=torch.float32)
        self.pipe.vae.eval().requires_grad_(False).to(device)
        net = self.pipe.transformer
        net.requires_grad_(False)
        for name, module in net.named_modules():
            if name.endswith("_moe_gen") or name.split(".")[-1] in {
                "proj_in", "proj_out", "time_embedder", "add_q_proj", "add_k_proj", "add_v_proj",
                "to_add_out", "norm_added_q", "norm_added_k", "k_norm_und_for_gen",
            }:
                module.requires_grad_(True)
        net.enable_gradient_checkpointing()
        net.to(device).train()
        self.optimizer = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=1e-5,
                                           betas=(0.9, 0.95), eps=1e-6, weight_decay=0., foreach=False)

    @torch.no_grad()
    def prepare(self, row):
        import av
        import numpy as np
        from PIL import ImageOps

        with av.open(str(self.root / row["video"])) as video:
            fps = float(video.streams.video[0].average_rate)
            frames = video.decode(video=0)
            clip = np.stack([np.asarray(ImageOps.fit(next(frames).to_image(), (320, 192))) for _ in range(9)])
        rgb = torch.from_numpy(clip).permute(3, 0, 1, 2).contiguous()[None].to(self.device, torch.float32)
        x = self.pipe._encode_video(rgb / 127.5 - 1.)
        ids, _ = self.pipe.tokenize_prompt(row["caption"], num_frames=9, height=192, width=320, fps=fps)
        text = self.pipe._prepare_text_segment(ids, self.device)
        vision = self.pipe._prepare_vision_segment(
            x, has_image_condition=False, mrope_offset=text.pop("vision_start_temporal_offset"),
            vision_fps=fps, curr=text["und_len"], device=self.device,
        )
        positions = torch.cat((text.pop("text_mrope_ids"), vision.pop("vision_mrope_ids")), dim=1)
        length = text["und_len"] + vision.pop("num_vision_tokens")
        t = torch.rand((), device=self.device)
        noise = torch.randn_like(x)
        times = (1000 * t).repeat(vision.pop("num_noisy_vision_tokens"))
        return dict(input_ids=text["input_ids"],
                    text_indexes=text["text_indexes"], und_len=text["und_len"], **vision,
                    position_ids=positions, sequence_length=length, vision_timesteps=times,
                    vision_tokens=[torch.lerp(x, noise, t)]), noise - x

    def update(self, row):
        self.optimizer.zero_grad(set_to_none=True)
        inputs, target = self.prepare(row)
        with torch.autocast("npu", dtype=torch.bfloat16):
            prediction = self.pipe.transformer(**inputs).sample[0]
        loss = nn.functional.mse_loss(prediction.float(), target.float())
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.optimizer.param_groups[0]["params"], 0.1, error_if_nonfinite=True)
        self.optimizer.step()
        return dict(loss=loss.item(), grad_norm=norm.item(), video_latent_elements=target.numel())


def run(args, cfg):
    import diffusers
    import transformers

    root = Path(diffusers.__file__).resolve().parent
    if (subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip() != DIFFUSERS
            or subprocess.check_output(["git", "diff", "HEAD"], cwd=root)):
        raise ValueError("Use the pinned, clean Diffusers source for both comparison runs")
    b = Backend(cfg["distributed"])
    if b.size != 1 or b.kind != "npu":
        raise ValueError("Expected a single Ascend device")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    world = args.implementation == "world"
    sdk = args.implementation == "drivingsdk"
    source = source_info("drivingsdk") if sdk else DIFFUSERS
    if world:
        recipe = get_model(MODEL)(cfg, b.device)
        runner = WorldTrainer(cfg, recipe, b)
        net = recipe.model.transformer
    else:
        runner = Reference(cfg, b.device)
        net = runner.pipe.transformer
    names = [key for key, p in net.named_parameters() if p.requires_grad]
    if sdk:
        from .drivingsdk.edge_generator import install_decoder

        install_decoder(net)
    manifest = dict(config=cfg, assets=descriptor_hashes(cfg), devices=1, device=b.api.get_device_name(0),
                    transformers=transformers.__version__, torch=str(torch.__version__), diffusers=DIFFUSERS,
                    implementation=args.implementation, source=candidate_source() if world else source,
                    trainable=hashlib.sha256(json.dumps(names).encode()).hexdigest(), deterministic=True)
    reference = controls(args, manifest, DIFFUSERS)
    clips = [json.loads(line) for line in (args.data / "metadata.jsonl").read_text().splitlines() if line.strip()]
    if len(clips) < args.steps:
        raise ValueError("Provide one clip per step")
    probes = (net.proj_in.bias, net.proj_out.bias)
    packed = {}

    def capture(module, args, kwargs):
        packed.update(kwargs)

    net.register_forward_pre_hook(capture, with_kwargs=True)
    torch.manual_seed(42)
    for step, clip in enumerate(clips[:args.steps], 1):
        packed.clear()
        before = torch.cat(probes).detach()
        b.synchronize()
        b.api.reset_peak_memory_stats()
        start = time.perf_counter()
        metrics = runner.update() if world else runner.update(clip)
        b.synchronize()
        elapsed = time.perf_counter() - start
        peak = b.api.max_memory_allocated()
        if world and metrics["window_ids"] != [step - 1]:
            raise ValueError("Unexpected clip order")
        features = {k: v.detach().cpu() for k, v in packed.items() if torch.is_tensor(v)}
        features["noise_input"] = packed["vision_tokens"][0].detach().cpu()
        traces = torch.stack((torch.cat([p.grad for p in probes]), torch.cat(probes).detach() - before))[None].cpu()
        row = dict(step=step, samples=[clip["video"]], input_sha256=[digest(features)],
                   tokens=[packed["sequence_length"]], supervised=[metrics["video_latent_elements"]],
                   lr=runner.optimizer.param_groups[0]["lr"], loss=metrics["loss"], grad_norm=metrics["grad_norm"],
                   seconds=elapsed, peak_bytes=peak)
        record(args.output, reference, row, traces, sdk=sdk)


if __name__ == "__main__":
    run(*parse_args(MODEL, __doc__))
