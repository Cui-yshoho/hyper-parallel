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

"""GR00T N1.7 LIBERO training, inference and strict NVIDIA checkpoint loading."""

import json
from pathlib import Path

import torch
from huggingface_hub import save_torch_state_dict
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from transformers.initialization import no_init_weights
from transformers.trainer_pt_utils import get_parameter_names

from ...data.libero import action_windows
from .isaac import position_weights
from .network import ActionHead, Backbone
from .processor import Processor


class GR00T(nn.Module):
    """Train an N1.7 action head on frozen Cosmos-Reason2 features."""

    weight_prefix = "_groot_model."
    input_keys = ("input_ids", "attention_mask", "pixel_values", "image_grid_thw", "mm_token_type_ids",
                  "state", "embodiment_id", "action", "action_mask")

    def __init__(self, config, processor_path, horizon, isaac):
        super().__init__()
        self.config = config
        self.isaac = isaac
        self.shard_blocks = False
        self.horizon = horizon
        self.backbone = Backbone(processor_path, config["select_layer"])
        self.action_head = ActionHead(config)
        if isaac:
            self.backbone.model.model.visual.position_weights = position_weights

    def fsdp_units(self):
        """Keep the frozen VLM outside the trainable self-attention and DiT groups."""
        if not self.shard_blocks:
            return ()
        head = self.action_head
        return (*head.vl_self_attention.transformer_blocks, *head.model.transformer_blocks)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def sample_noise(self, actions):
        if self.isaac:
            return torch.randn(actions.shape, device=actions.device, dtype=actions.dtype)
        return torch.normal(0., 1., size=actions.shape, device=actions.device, dtype=actions.dtype)

    def _prepare(self, inputs):
        device = next(self.parameters()).device
        batch = {k: inputs[k].to(device) for k in self.input_keys if k in inputs}
        features, image, valid = self.backbone(batch)
        ids = batch["embodiment_id"]
        context, state = self.action_head.condition(features, batch["state"], ids)
        return batch, (ids, context, state, image, valid)

    def flow_loss(self, inputs):
        batch, conditioning = self._prepare(inputs)
        actions, mask = batch["action"], batch["action_mask"]
        noise = self.sample_noise(actions)
        time = self.action_head.sample_time(len(actions), device=actions.device, dtype=actions.dtype)
        t = time[:, None, None]
        noisy = (1 - t) * noise + t * actions
        buckets = (time * self.config["num_timestep_buckets"]).long()
        prediction = self.action_head(noisy, buckets, *conditioning)
        error = F.mse_loss(prediction, actions - noise, reduction="none")
        return (error * mask).sum() / (mask.sum() + 1e-6)

    def forward(self, batch):
        inputs = {k: batch[k] for k in self.input_keys if k in batch}
        with torch.autocast(next(self.parameters()).device.type, dtype=torch.bfloat16):
            return self.flow_loss(inputs), {}

    @torch.no_grad()
    def predict_action_chunk(self, batch, *, noise=None):
        self.eval()
        with torch.autocast(next(self.parameters()).device.type, dtype=torch.bfloat16):
            _, conditioning = self._prepare(batch)
            context = conditioning[1]
            shape = (len(context), self.config["action_horizon"], self.config["max_action_dim"])
            if noise is None:
                actions = torch.normal(0., 1., size=shape, dtype=context.dtype, device=context.device)
            else:
                actions = noise.to(context)
            steps = self.config["num_inference_timesteps"]
            for step in range(steps):
                bucket = int(step / steps * self.config["num_timestep_buckets"])
                time = torch.full((len(actions),), bucket, device=actions.device)
                actions = actions + self.action_head(actions, time, *conditioning) * (1. / steps)
        return actions[:, :self.horizon, :7]


def load_policy(path: Path, processor_path=None, horizon=None, isaac=False):
    """Load raw NVIDIA shards or a policy export with the legacy outer prefix."""
    config = json.loads((path / "config.json").read_text())
    if config.get("type") == "groot":
        if config.get("action_decode_transform") != "libero":
            raise ValueError("Expected LIBERO gripper decoding")
        horizon = horizon or config["n_action_steps"]
        if horizon > config["chunk_size"]:
            raise ValueError("Execution horizon exceeds the trained GR00T chunk")
        isaac = (path / "isaac_numerics").exists()
        steps = json.loads((path / "policy_preprocessor.json").read_text())["steps"]
        processor_path = next(step["config"]["model_name"] for step in steps
                              if step["registry_name"] == "groot_n1_7_vlm_encode_v1")
        architecture = path / "architecture.json"
        if not architecture.exists():
            architecture = Path(config["base_model_path"]) / "config.json"
        config = json.loads(architecture.read_text())
    required = ("use_alternate_vl_dit", "use_vlln", "use_vl_self_attention", "add_pos_embed")
    if (config["model_type"] != "Gr00tN1d7" or not all(config[k] for k in required)
            or config.get("attend_text_every_n_blocks", 2) != 2):
        raise ValueError("Expected the GR00T N1.7 checkpoint")
    if horizon is not None and not 1 <= horizon <= config["action_horizon"]:
        raise ValueError("Invalid GR00T execution horizon")
    with no_init_weights():
        model = GR00T(config, processor_path, horizon or config["action_horizon"], isaac)
    index = path / "model.safetensors.index.json"
    files = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
    state = {}
    for file in sorted(files):
        for key, tensor in load_file(path / file).items():
            name = key.removeprefix(model.weight_prefix)
            if name in state:
                raise ValueError(f"Duplicate GR00T parameter {name}")
            state[name] = tensor
    embedding = "backbone.model.model.language_model.embed_tokens.weight"
    head = "backbone.model.lm_head.weight"
    tied = state.get(embedding, state.get(head))
    if tied is None or not torch.equal(state.get(head, tied), tied):
        raise ValueError("Missing or inconsistent tied Qwen embedding and head")
    state[embedding] = state[head] = tied
    model.load_state_dict(state, strict=True)
    return model


class Recipe:
    """Construct LIBERO supervision and preserve the external policy interchange format."""

    count_name = "valid_action_elements"

    def __init__(self, cfg: dict, device: torch.device):
        self.device = device
        self.checkpoint = Path(cfg["pretrained"]).resolve()
        args = cfg["model_args"]
        horizon = args["chunk_size"]
        self.dataset = action_windows(Path(cfg["data"]["path"]), horizon, return_uint8=True)
        self.model = load_policy(self.checkpoint, args["processor_path"], horizon, args["numerics"] == "isaac")
        self.model.shard_blocks = args["shard_blocks"]
        head = self.model.action_head
        head.vl_self_attention.activation_checkpointing = args["activation_checkpointing"]
        head.model.activation_checkpointing = args["activation_checkpointing"]
        config = self.model.config
        mapping = json.loads((self.checkpoint / "embodiment_id.json").read_text())
        packing = dict(state_horizon=1, action_horizon=config["action_horizon"], valid_action_horizon=horizon,
                       max_state_dim=config["max_state_dim"], max_action_dim=config["max_action_dim"],
                       language_key="task", formalize_language=True, embodiment_tag=args["embodiment_tag"],
                       embodiment_mapping=mapping, normalize_min_max=True, clip_outliers=True,
                       state_dropout_prob=config["state_dropout_prob"], use_percentiles=True)
        vision = {key: config[key] for key in ("image_crop_size", "image_target_size", "shortest_image_edge",
                                               "crop_fraction", "use_albumentations", "letter_box_transform")}
        vision.update(model_name=str(args["processor_path"]), device="cpu")
        stats = {f"{key}.{bound}": torch.as_tensor(self.dataset.meta.stats[key][bound], dtype=torch.float32)
                 for key in ("action", "observation.state") for bound in ("min", "max")}
        self.pre = Processor(args["processor_path"], stats, packing, vision)
        self.model.to(device).train()

    def batch(self, samples):
        inputs = self.pre(torch.utils.data.default_collate(samples))
        return inputs, int(inputs["action_mask"].sum())

    def optimizer(self, model):
        excluded = ["bias", "layernorm", "rmsnorm", r"(?:^|\.)norm(?:$|\.)", r"_norm(?:$|\.)"]
        decay = set(get_parameter_names(model, [nn.LayerNorm], excluded))
        groups = [{"params": []}, {"params": [], "weight_decay": 0.}]
        for name, param in model.named_parameters():
            if param.requires_grad:
                groups[int(name not in decay)]["params"].append(param)
        return torch.optim.AdamW(groups, lr=1e-4, weight_decay=1e-5, fused=False)

    def export(self, state, path, step):
        if self.model.isaac:
            (path / "isaac_numerics").write_text("1\n", encoding="utf-8")
        visual = dict(type="VISUAL", shape=[3, 256, 256])
        inputs = {"observation.images.wrist_image": visual, "observation.images.image": visual,
                  "observation.state": dict(type="STATE", shape=[8])}
        config = dict(type="groot", device="cpu", base_model_path=str(self.checkpoint),
                      pretrained_path=str(self.checkpoint), use_flash_attention=False, optimizer_fused=False,
                      chunk_size=self.model.horizon, n_action_steps=self.model.horizon, input_features=inputs,
                      output_features={"action": dict(type="ACTION", shape=[7])}, action_decode_transform="libero",
                      embodiment_tag=self.pre.packing["embodiment_tag"])
        (path / "config.json").write_text(json.dumps(config, indent=2))
        (path / "architecture.json").write_text(json.dumps(self.model.config, indent=2))
        weights = {self.model.weight_prefix + n: v for n, v in state.items()}
        # Distributed export gathers aliases into separate tensors. Keep the embedding as owner.
        weights[self.model.weight_prefix + "backbone.model.lm_head.weight"] = weights[
            self.model.weight_prefix + "backbone.model.model.language_model.embed_tokens.weight"
        ]
        save_torch_state_dict(weights, str(path), max_shard_size="64GB")
        self.pre.save(path)
