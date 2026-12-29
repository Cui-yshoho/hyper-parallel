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

"""Ascend compatibility for the pinned Cosmos Framework DROID worker process."""

import os
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist


def attention(query, key, value, *, is_causal=False, causal_type=None, cumulative_seqlen_Q=None,
              cumulative_seqlen_KV=None, max_seqlen_Q=None, max_seqlen_KV=None):
    """Keep packed examples separate, including padding segments in the upstream two-way attention."""
    import torch_npu

    if cumulative_seqlen_Q is not None:
        q, k = cumulative_seqlen_Q.tolist(), cumulative_seqlen_KV.tolist()
        if (len(q) != len(k) or q[0] or k[0] or q[-1] != query.shape[1] or k[-1] != key.shape[1]
                or q != sorted(q) or k != sorted(k)):
            raise ValueError("Invalid packed attention boundaries")
        parts = [attention(query[:, a:b], key[:, c:d], value[:, c:d], is_causal=is_causal)
                 for a, b, c, d in zip(q, q[1:], k, k[1:]) if a < b]
        return torch.cat(parts, 1)
    if (query.shape[0] != 1 or key.shape != value.shape or not key.shape[1]
            or (is_causal and query.shape[1] != key.shape[1])):
        raise ValueError("Expected single-sample DROID two-way attention")
    mask = None
    if is_causal:
        mask = torch.ones((query.shape[1], key.shape[1]), dtype=torch.bool, device=query.device).triu_(1)
    return torch_npu.npu_fusion_attention(
        query.contiguous(), key.contiguous(), value.contiguous(), query.shape[2], "BSND",
        atten_mask=mask, scale=query.shape[-1] ** -0.5, keep_prob=1.0,
    )[0]


class _VaeTorch:
    """Keep the Wan encoder and feature caches in the NCDHW layout supported by Ascend."""

    channels_last_3d = torch.contiguous_format

    def __getattr__(self, name):
        return getattr(torch, name)


class _Stats:
    """Use the host group only for the tiny FP64 statistics unsupported by HCCL."""

    def __getattr__(self, name):
        return getattr(dist, name)

    @staticmethod
    def all_reduce(tensor, group=None):
        if tensor.dtype != torch.float64:
            return dist.all_reduce(tensor, group=group)
        if dist.get_world_size(group) != dist.get_world_size():
            raise ValueError("DROID reference requires a single data-parallel group")
        value = tensor.cpu()
        dist.all_reduce(value)
        tensor.copy_(value)


def initialize(toml: Path, *, inference=False):
    """Initialize a fresh torchrun process before importing the NVIDIA training pipeline."""
    from torch_npu.contrib import transfer_to_npu  # noqa: F401
    from cosmos_framework.configs.core import flags

    flags.DEVICE = "npu"
    from cosmos_framework.configs.toml_config.sft_config import load_experiment_from_toml
    from cosmos_framework.parallelism import context as distributed
    from cosmos_framework.runtime.launch.context_managers import distributed_init

    cfg = load_experiment_from_toml(str(toml), extra_overrides=[])
    if inference:
        cfg.model.config.parallelism.data_parallel_shard_degree = 1
        cfg.model.config.parallelism.vae_load_balance_group_size = 1
        cfg.model.config.ema.enabled = False
        cfg.executor.config.ema.enabled = False
        cfg.model.executor_config.ema.enabled = False
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("cpu:gloo,npu:hccl")
    with distributed_init():
        distributed.init()
    from cosmos_framework.model.mot.attention import mot_attention
    from cosmos_framework.model.tokenizer.visual.wan_vae import wan2pt2
    from cosmos_framework.trainer.pipelines.mot import modality_reduction

    mot_attention.attention = attention
    modality_reduction.dist = _Stats()
    wan2pt2._enable_channels_last = lambda *args: None
    wan2pt2.torch = _VaeTorch()
    return configure(cfg, inference=inference)


def configure(cfg: Any, *, inference: bool = False) -> Any:
    """Apply the fixed action benchmark settings after runtime-specific initialization.

    Args:
        cfg: Cosmos experiment configuration for the selected checkout.
        inference: Whether to use the single-device inference settings.

    Returns:
        The configured experiment with deterministic dataset ordering.
    """
    cfg.model.config.compile.enabled = False
    cfg.optimizer.optimizer_type = "adamw"
    loader = cfg.dataloader_train.dataloader
    loader.pin_memory = loader.persistent_workers = False
    loader.num_workers = 0
    loader.prefetch_factor = None
    loader.batch_size = 1
    loader.in_order = True
    name, = loader.datasets
    if name not in ("libero", "droid"):
        raise ValueError("Expected a single LIBERO or DROID action dataset")
    dataset = loader.datasets[name].dataset
    tokenizer = str(Path(os.environ["COSMOS_CKPT"]) / "text_tokenizer")
    dataset.tokenizer_config.pretrained_model_name = tokenizer
    cfg.model.config.vlm_config.tokenizer.pretrained_model_name = tokenizer
    if name == "droid":
        dataset.use_image_augmentation = False
    # The NVIDIA iterable assigns disjoint episodes to ranks before streaming windows in order.
    dataset.iterable_shuffle = True
    dataset.episode_shuffle_seed = 42
    dataset.cfg_dropout_rate = 0.0
    cfg.validate()
    if inference:
        from cosmos_framework.model.mot import inference_text_kv_memory

        if dist.get_world_size() != 1:
            raise ValueError("Run one Nano inference process per device")
        cfg.model.config.parallelism.enable_inference_mode = True
        cfg.model.config.parallelism.fsdp_master_dtype = "bfloat16"
        inference_text_kv_memory.attention = cached_attention
    return cfg


def cached_attention(*args, return_lse=False, **kwargs):
    """Handle generation queries with cached text keys on Ascend."""
    if return_lse:
        raise ValueError("Attention log-normalizers are unsupported")
    return attention(*args, **kwargs)
