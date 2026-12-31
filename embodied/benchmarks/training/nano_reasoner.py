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

"""Eight-rank VideoPhy-2 SFT with Transformers, DrivingSDK and WorldTrainer."""

import hashlib
from pathlib import Path
import subprocess
import time

import torch
from torch import distributed as dist, nn

from embodied.checkpoint import descriptor_hashes
from embodied.distributed.backend import init_backend, local
from embodied.models.cosmos3_reasoner_edge.data import VideoDialogs
from embodied.models.registry import get_model
from embodied.trainer import WorldTrainer

from .reasoner import WORLD_BASE, digest, native_batch, source_info, world_source
from .video_pair import controls, parse_args, record

MODEL = "cosmos3_reasoner_nano"


def _hf_model(path):
    # The two pinned Cosmos Framework versions expose different processor factories.
    import cosmos_framework
    from cosmos_framework.configs.base.reasoner.experiment.videophy2_dataflow_roles import VideoPhy2Processor
    from cosmos_framework.data.reasoner.processors.factory import build_processor
    from cosmos_framework.trainer.optimization.lr_scheduler import LambdaWarmUpCosineScheduler
    from transformers import Qwen3VLForConditionalGeneration

    root = Path(cosmos_framework.__file__).resolve().parent
    if (subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip() != WORLD_BASE
            or subprocess.check_output(["git", "diff", "HEAD"], cwd=root)):
        raise ValueError("Unexpected Cosmos Framework reference")
    processor = VideoPhy2Processor(build_processor(path, config_variant="hf"))
    backbone, info = Qwen3VLForConditionalGeneration.from_pretrained(
        path, local_files_only=True, dtype=torch.float32, attn_implementation="sdpa",
        output_loading_info=True,
    )
    if any(info.values()):
        raise ValueError(f"Incomplete Nano weights: {info}")
    return backbone, processor, LambdaWarmUpCosineScheduler


def _sdk_model(path):
    # Load the patched Qwen implementation, including its fused RoPE, RMSNorm and MLP.
    from cosmos_framework.configs.base.reasoner.experiment.videophy2_dataflow_roles import VideoPhy2Processor
    from cosmos_framework.data.generator.processors import build_processor
    from cosmos_framework.model.generator.reasoner.qwen3_vl.qwen3_vl import (
        Qwen3VLConfig, Qwen3VLForConditionalGeneration,
    )
    from cosmos_framework.model.generator.utils.safetensors_loader import load_vlm_model
    from cosmos_framework.utils.functional.lr_scheduler import LambdaWarmUpCosineScheduler

    processor = VideoPhy2Processor(build_processor(path))
    config = Qwen3VLConfig.from_pretrained(path, local_files_only=True)
    config.text_config.dtype = torch.float32
    with torch.device("meta"):
        backbone = Qwen3VLForConditionalGeneration._from_config(config, dtype=torch.float32, attn_implementation="sdpa")
    # All parameters come from the checkpoint. RoPE buffers are non-persistent.
    backbone.to_empty(device="cpu")
    backbone.model.visual.rotary_pos_emb.init_weights(buffer_device=torch.device("cpu"))
    backbone.model.language_model.rotary_emb.init_weights(buffer_device=torch.device("cpu"))
    load_vlm_model(backbone, path, credential_path=None, parallel_dims=None)
    return backbone, processor, LambdaWarmUpCosineScheduler


class Reference(nn.Module):
    """Apply the same PyTorch FSDP2 policy and optimizer to the HF and patched Qwen models."""

    reshard_units_after_forward = True

    def __init__(self, cfg, backend, *, sdk=False):
        super().__init__()
        self.backend = backend
        self.dataset = VideoDialogs(Path(cfg["data"]["path"]))
        build = _sdk_model if sdk else _hf_model
        self.backbone, self.processor, scheduler = build(cfg["pretrained"])
        if sdk:
            # The fork's blocks are plain nn.Modules. HF's enable flag alone does not checkpoint them.
            from cosmos_framework.configs.base.defaults.activation_checkpointing import ActivationCheckpointingConfig
            from cosmos_framework.model.generator.parallelize_vlm import apply_ac

            blocks = apply_ac(self.backbone, ActivationCheckpointingConfig(mode="full"))
            if len(blocks) != len(self.backbone.model.language_model.layers) + len(self.backbone.model.visual.blocks):
                raise ValueError("Incomplete DrivingSDK activation checkpointing")
        else:
            self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        visual = self.backbone.model.visual
        for layer in (visual.patch_embed, visual.blocks, visual.pos_embed):
            layer.requires_grad_(False)
        self.to(backend.device).train()
        self.schedule = scheduler(warm_up_steps=[5], cycle_lengths=[cfg["training"]["steps"]],
                                  f_start=[0.05], f_min=[0.1], f_max=[1.])
        backend.parallelize(self)
        self.params = [(p, nn.Parameter(local(p).detach())) for p in self.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW([v for _, v in self.params], lr=1e-6, betas=(0.9, 0.95),
                                           weight_decay=0.1, foreach=False)

    def fsdp_units(self):
        text = self.backbone.model.language_model
        return text.embed_tokens, *text.layers, self.backbone.lm_head

    def forward(self, inputs):
        with torch.autocast("npu", dtype=torch.bfloat16):
            return self.backbone(**inputs, use_cache=False, return_dict=True).loss

    def host(self, index):
        return native_batch(self.processor, self.dataset[index])

    def update(self, index, step):
        b = self.backend
        self.zero_grad(set_to_none=True)
        self.optimizer.zero_grad(set_to_none=True)
        batch = self.host(index)
        count = int(batch["labels"][:, 1:].ne(-100).sum())
        total = b.reduce(count)
        loss = self({k: v.to(b.device) for k, v in batch.items()})
        b.backward(loss * (count * b.size / total))
        norm = b.clip(self, 1.)
        for param, view in self.params:
            view.data = local(param).detach()
            view.grad = local(param.grad) if param.grad is not None else None
        lr = float(1e-6 * self.schedule(step))
        self.optimizer.param_groups[0]["lr"] = lr
        self.optimizer.step()
        return dict(loss=b.reduce(loss.item() * count) / total, grad_norm=norm, lr=lr, supervised_tokens=int(total))


def candidate_source():
    """Bind the Edge shared components and Nano-specific freeze and FSDP policy."""
    from embodied.models import modeling_qwen3_vl
    from embodied.models.cosmos3_reasoner_nano import model

    digest = hashlib.sha256(world_source()["sha256"].encode())
    for module in (model, modeling_qwen3_vl):
        digest.update(Path(module.__file__).read_bytes())
    return digest.hexdigest()


def run(args, cfg, b):
    from transformers import __version__ as hf_version

    if b.size != 8 or b.kind != "npu" or hf_version != "4.57.1":
        raise ValueError("Expected eight Ascend devices and Transformers 4.57.1")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(1993)
    world = args.implementation == "world"
    sdk = args.implementation == "drivingsdk"
    source = source_info("drivingsdk") if sdk else WORLD_BASE
    if world:
        recipe = get_model(MODEL)(cfg, b.device)
        trainer = WorldTrainer(cfg, recipe, b)
        net = recipe.model.backbone
    else:
        recipe = Reference(cfg, b, sdk=sdk)
        net = recipe.backbone
    if len(recipe.dataset) < args.steps * b.size:
        raise ValueError("Provide one distinct dialog per rank and update")
    probes = (net.model.language_model.layers[0].input_layernorm.weight, net.model.visual.merger.linear_fc2.bias)
    manifest = dict(config=cfg, assets=descriptor_hashes(cfg), devices=b.size, device=b.api.get_device_name(0),
                    transformers=hf_version, torch=str(torch.__version__), implementation=args.implementation,
                    source=candidate_source() if world else source, deterministic=True)
    reference = controls(args, manifest, WORLD_BASE, b.rank)
    inputs = {}

    def capture(module, args, kwargs):
        # The training model owns the labels, while its Qwen backbone receives only features.
        batch = args[0] if world else kwargs
        inputs.update({key: value for key, value in batch.items() if torch.is_tensor(value)})

    (recipe.model if world else net).register_forward_pre_hook(capture, with_kwargs=True)
    torch.manual_seed(1993 + b.rank)
    for step in range(args.steps):
        index = step * b.size + b.rank
        inputs.clear()
        before = [local(p).detach().clone() for p in probes]
        b.synchronize()
        dist.barrier()
        b.api.reset_peak_memory_stats()
        start = time.perf_counter()
        metrics = trainer.update() if world else recipe.update(index, step)
        b.synchronize()
        elapsed = b.reduce(time.perf_counter() - start, dist.ReduceOp.MAX)
        peak = b.reduce(b.api.max_memory_allocated(), dist.ReduceOp.MAX)
        grad = torch.cat([local(p.grad).detach().flatten() for p in probes])
        delta = torch.cat([(local(p).detach() - saved).flatten() for p, saved in zip(probes, before)])
        evidence = torch.stack((grad, delta)).cpu()
        host = {key: value.detach().cpu() for key, value in inputs.items()}
        item = (recipe.dataset.rows[index]["id"], digest(host), host["input_ids"].numel(),
                int(host["labels"][:, 1:].ne(-100).sum()))
        ranks = b.gather((item, evidence))
        names, digests, tokens, counts = zip(*(r[0] for r in ranks))
        traces = torch.stack([r[1] for r in ranks])
        if not min(counts) or sum(counts) != metrics["supervised_tokens"]:
            raise ValueError("Invalid Nano supervision")
        if world and metrics["window_ids"] != list(range(step * 8, step * 8 + 8)):
            raise ValueError("Unexpected Nano sample order")
        row = dict(step=step + 1, samples=list(names), input_sha256=list(digests), tokens=list(tokens),
                   supervised=list(counts), lr=metrics["lr"], loss=metrics["loss"], grad_norm=metrics["grad_norm"],
                   seconds=elapsed, peak_bytes=int(peak))
        record(args.output, reference, row, traces, b.rank, sdk=sdk)


def main():
    args, cfg = parse_args(MODEL, __doc__, schedule=True)
    with init_backend(cfg["distributed"]) as backend:
        run(args, cfg, backend)


if __name__ == "__main__":
    main()
