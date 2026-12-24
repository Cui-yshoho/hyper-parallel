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


"""Predict a single LIBERO action chunk from an export and measure unpadded errors."""

import argparse
import json
from pathlib import Path

import torch

from ..config import load_config


def predict_pi05(path, root, device, index):
    """Run the saved π0.5 processors on one observation with both cameras."""
    from lerobot.policies.factory import make_pre_post_processors

    from ..models.pi05.model import build_data, load_policy

    policy = load_policy(path).to(device).eval()
    pre, post = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=str(path))
    sample = build_data(root, policy.config)[index]
    observation = {k: v for k, v in sample.items() if k.startswith("observation.") or k == "task"}
    inputs = pre(torch.utils.data.default_collate([observation]))
    if "observation.images.image2" not in inputs:
        raise ValueError("Missing π0.5 wrist camera after preprocessing")
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}
    return post(policy.predict_action_chunk(batch).cpu()), sample


def predict_fastwam(path, root, device, index, wan, seed):
    """Condition only on the first frame, current state and task instruction."""
    from ..models.fastwam.model import load_export
    from ..models.fastwam.processor import build_dataset, prepare

    policy, processor, config = load_export(path, wan, device)
    dataset = build_dataset(root, config)
    sample = dataset[index]
    item = prepare(sample, processor)
    output = policy.infer_action(prompt=item["prompt"], input_image=item["video"][:, 0],
                                 proprio=item["proprio"][0], action_horizon=32, seed=seed)
    normalizer = processor.normalizer.normalizers["action"]["default"]
    return normalizer.backward(output["action"].unsqueeze(0)), sample


@torch.inference_mode()
def main():
    """Evaluate one chosen anchor without a simulator."""
    from .errors import action_errors

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("pi05", "fastwam"))
    parser.add_argument("export", type=Path)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--wan-path", type=Path)
    args = parser.parse_args()
    cfg = load_config(args.model, [])
    root = args.data or Path(cfg["data"]["path"])
    device = torch.device(args.device)
    if args.index < 0 or not root.is_dir():
        parser.error("Expected a nonnegative index and a LIBERO directory via ASSET_ROOT or --data")
    if device.type != "cpu":
        getattr(torch, device.type).set_device(device)
    torch.manual_seed(args.seed)
    if args.model == "pi05":
        prediction, sample = predict_pi05(args.export, root, device, args.index)
    else:
        wan = args.wan_path or Path(cfg["model_args"]["wan_path"])
        prediction, sample = predict_fastwam(args.export, root, device, args.index, wan, args.seed)
    target = sample["action"].unsqueeze(0)
    valid = (~sample["action_is_pad"])[None, :, None].expand_as(target)
    result = action_errors(prediction.cpu(), target, valid)
    print(json.dumps(dict(model=args.model, index=args.index, seed=args.seed, shape=list(prediction.shape),
                          episode=int(sample["episode_index"]), frame=int(sample["frame_index"]), **result),
                     allow_nan=False))


if __name__ == "__main__":
    main()
