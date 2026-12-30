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

"""Independent eight-way DROID flow matching with native DCP weights."""

import json
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp

from ..wan.encoders import MEAN, STD, load_vae
from .droid import Droid, encode, noise
from .network import Nano, frequency_signature


def parameter_groups(model):
    main, actions = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (actions if "action" in name else main).append(p)
    return [dict(params=params, initial_lr=lr, lr=lr * .4, updates=0)
            for params, lr in ((main, .0002), (actions, .001))]


class DroidAdamW(torch.optim.AdamW):
    """Checkpoint each trainable shard's power EMA and the two learning-rate schedules."""

    exponent = 1 + np.roots([1, 7, 16 - .1 ** -2, 12 - .1 ** -2]).real.max()

    @torch.no_grad()
    def step(self, closure=None):
        loss = super().step(closure)
        for group in self.param_groups:
            n = group["updates"] = group["updates"] + 1
            group["lr"] = group["initial_lr"] * (.4 * (100000 - n) / 100000)
            params = group["params"]
            if n == 1:
                for p in params:
                    self.state[p]["ema"] = p.detach().clone()
            else:
                ema = [self.state[p]["ema"] for p in params]
                beta = (1 - 1 / n) ** self.exponent
                torch._foreach_mul_(ema, beta)
                torch._foreach_add_(ema, params, alpha=1 - beta)
        return loss


class Objective(Nano):
    """Apply FSDP before materializing either the initial or the trained weights."""

    def __init__(self, checkpoint):
        super().__init__()
        self.checkpoint = checkpoint

    def shard_for_training(self, mesh):
        self.shard(mesh)
        manifest = self.checkpoint / "frequencies.json"
        trained = manifest.is_file()
        if trained and json.loads(manifest.read_text()) != frequency_signature(self):
            raise ValueError("The DROID export uses different time or rotary frequencies")
        state = {"net." + k: v for k, v in self.state_dict().items() if trained or "action" not in k}
        group = dist.new_group(backend="gloo")
        try:
            dcp.load(state, checkpoint_id=self.checkpoint / "model", process_group=group)
        finally:
            dist.destroy_process_group(group)

    @torch.no_grad()
    def clip_sharded_gradients(self, limit):
        """Preserve the optimizer's parameter order and the reference mesh norm reduction."""
        params = [p for group in parameter_groups(self) for p in group["params"] if p.grad is not None]
        norms = torch._foreach_norm([p.grad.to_local() for p in params], 2.)
        squared = torch.linalg.vector_norm(torch.stack(norms).float(), 2.).pow(2.)
        dist.all_reduce(squared)
        norm = squared.pow(.5)
        if not torch.isfinite(norm):
            raise FloatingPointError("Nonfinite DROID gradient norm")
        torch.nn.utils.clip_grads_with_norm_(params, limit, norm, foreach=True)
        return norm.item()


class Recipe:
    """Use the existing WorldTrainer window, restart and export interfaces."""

    count_name = "samples"

    def __init__(self, cfg, device):
        if not dist.is_initialized() or dist.get_world_size() != 8:
            raise ValueError("The Nano DROID recipe requires eight ranks")
        self.rank = dist.get_rank()
        self.device = device
        args, train = cfg["model_args"], cfg["training"]
        self.dataset = Droid(Path(cfg["data"]["path"]), Path(args["tokenizer_path"]),
                             train["steps"], self.rank, 8, train["seed"])
        with torch.device("meta"):
            self.model = Objective(Path(cfg["pretrained"]))
        vae, _ = load_vae(Path(args["wan_path"]))
        self.vae = vae.eval().requires_grad_(False).to(device=device, dtype=torch.bfloat16)
        self.mean, std = (torch.tensor(v, device=device, dtype=torch.bfloat16).reshape(1, -1, 1, 1, 1)
                          for v in (MEAN, STD))
        self.scale = 1. / std

    def batch(self, samples):
        sample, = samples
        v = encode(self.vae, sample["video"].to(self.device), self.mean, self.scale)
        # The packer terminates the chat turn and opens the generation span.
        ids = torch.cat((sample["text_token_ids"], torch.tensor([151645, 151652]))).to(self.device)
        return (ids, *noise(v, sample["action"].to(self.device), sample["step"], self.rank)), 1

    @staticmethod
    def optimizer(model):
        return DroidAdamW(parameter_groups(model), betas=(.9, .99), weight_decay=.05, fused=True)

    def export(self, state, path, step):
        dcp.save({"net." + k: v for k, v in state.items()}, checkpoint_id=path / "model", no_dist=True)
        (path / "frequencies.json").write_text(json.dumps(frequency_signature(self.model)))
