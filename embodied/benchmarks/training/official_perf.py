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

"""Time a verified official model replay and WorldTrainer in separate Python environments."""

import argparse
from contextlib import ExitStack
import hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils._pytree import tree_map

from .capture import fingerprint
from .metrics import measure_rank
from .official import _read, _reference, _seed, _snapshot
from .official_evidence import verified_capture
from .policy_convergence import _write
from .trajectory import _probe


def _device(batch):
    return tree_map(lambda x: x.to("npu:0") if torch.is_tensor(x) else x, batch)


class _PiLoss(torch.nn.Module):
    """Receive the already transformed image, text and flow tensors at the model boundary."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, inputs):
        return self.model.flow_loss(*inputs), {}


def _world(root, out, stack, pi, batches):
    # Only the WorldTrainer environment provides the recipe dependencies.
    from embodied.distributed.backend import init_backend
    from embodied.models.registry import get_model
    from embodied.trainer import WorldTrainer

    cfg = _read(root / "candidate/resolved-0.json")
    cfg["output_dir"] = str(out)
    cfg["training"]["steps"] = len(batches)
    backend = stack.enter_context(init_backend(cfg["distributed"]))
    if backend.size != 1 or cfg["training"]["shuffle"]:
        raise ValueError("Replay requires a single device and sequential batches")
    recipe = get_model(cfg["model"])(cfg, backend.device)
    core = recipe.model.policy.model if pi else recipe.model._groot_model
    model = _PiLoss(recipe.model) if pi else recipe.model

    def prepare(samples):
        batch, = samples
        count = batch[4].shape[1] if pi else int(batch["action_mask"].sum())
        return _device(batch), count

    replay = SimpleNamespace(dataset=batches, batch=prepare, model=model,
                             optimizer=recipe.optimizer, count_name=recipe.count_name)
    trainer = WorldTrainer(cfg, replay, backend)
    return lambda index: trainer.update()["loss"], dict(core.named_parameters()), trainer.optimizer


def _upstream(root, stack, pi, batches, rows, commit):
    model, named, optimizer, actual = _reference(root, pi)
    if actual != commit:
        raise ValueError("Official checkout differs from accuracy run")
    if pi:
        # OpenPI is isolated from the LeRobot installation.
        from openpi.models_pytorch import preprocessing_pytorch as prep

        preprocess = prep.preprocess_observation_pytorch
        stack.enter_context(patch.object(prep, "preprocess_observation_pytorch",
                                         lambda ob, train: preprocess(ob, train=False)))
        states = [r["inputs"]["model"]["observation.state"] for r in rows]
        states = [torch.tensor(s["values"], dtype=torch.float32).reshape(s["shape"]) for s in states]

    def update(index):
        batch = _device(batches[index])
        optimizer.zero_grad(set_to_none=True)
        if pi:
            images, masks, tokens, token_mask, actions, noise, time = batch
            obs = SimpleNamespace(images=dict(zip(prep.IMAGE_KEYS, images, strict=True)),
                                  image_masks=dict(zip(prep.IMAGE_KEYS, masks, strict=True)),
                                  tokenized_prompt=tokens, tokenized_prompt_mask=token_mask,
                                  state=_device(states[index]), token_ar_mask=None, token_loss_mask=None)
            loss = model(obs, actions, noise=noise, time=time).mean()
        else:
            with torch.autocast("npu", dtype=torch.bfloat16):
                loss = model(batch)["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        return loss.item()

    return update, named, optimizer


def _run(root, out, side, repeat):
    gate, plan, rows = verified_capture(root)
    pi = gate["upstream"] == "openpi"
    out.mkdir(parents=True)
    paths = [root / "batches" / f"{i + 1}.pt" for i in range(len(rows))]
    inputs = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
    batches = [torch.load(path, weights_only=True, map_location="cpu") for path in paths]
    torch.npu.set_device(0)
    _seed(plan["seed"])
    with ExitStack() as stack:
        if side == "reference":
            step, named, optimizer = _upstream(root, stack, pi, batches, rows, gate["commit"])
        else:
            step, named, optimizer = _world(root, out, stack, pi, batches)
        _snapshot(root, out, named, pi, "initial.json")
        params = [p for _, p in sorted(named.items()) if p.requires_grad]
        losses = []

        def update():
            index = len(losses)
            _seed(plan["seed"] + index)
            loss = step(index)
            if loss != rows[index]["metrics"]["loss"]:
                raise ValueError(f"Replay diverged at step {index + 1}: {loss} vs {rows[index]['metrics']['loss']}")
            losses.append(loss)
            return 1

        api = torch.npu
        record = measure_rank(plan, 0, update, api.synchronize, lambda: None, api.reset_peak_memory_stats,
                              lambda: (api.max_memory_allocated(), api.max_memory_reserved()))
        fields = dict(after=params, grad=[p.grad for p in params])
        for key in ("exp_avg", "exp_avg_sq"):
            fields[key] = [optimizer.state[p][key] for p in params]
        probes = {k: fingerprint(_probe(values, len(rows) - 1)) for k, values in fields.items()}
        if any(rows[-1]["probes"][k] != v for k, v in probes.items()):
            raise ValueError("Final optimizer or model probes differ from aligned replay")
        _write(out / "result.json", dict(side=side, repeat=repeat, gate=gate, plan=plan, inputs=inputs,
                                         losses=losses, probes=probes, record=record))
        print(side, repeat, record["elapsed_s"], flush=True)


def main() -> None:
    """Run a single fresh process per side and repeat."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--side", choices=("reference", "worldtrainer"), required=True)
    parser.add_argument("--repeat", type=int, choices=range(3), required=True)
    args = parser.parse_args()
    _run(args.capture, args.output / args.side / str(args.repeat), args.side, args.repeat)


if __name__ == "__main__":
    main()
