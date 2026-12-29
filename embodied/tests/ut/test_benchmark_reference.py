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

"""Offline tests for matched updates and native training windows."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import yaml

from benchmarks.training.accuracy import compare
from benchmarks.training.adapters import wan_native, world
from benchmarks.training.runner import support
from benchmarks.training.suite import CONFIGS, MODELS


class _Policy(torch.nn.Linear):
    def forward(self, inputs):
        return super().forward(inputs).square().mean(), {}


class _Objective(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.policy = _Policy(3, 1)

    def forward(self, inputs):
        return self.policy(inputs)


class _Recipe:
    count_name = "action_steps"
    dataset = range(7)

    def __init__(self, cfg, device):
        self.model = _Objective()

    def batch(self, samples):
        return torch.full((1, 3), 1.0 + samples[0]), 1

    def optimizer(self, model):
        return torch.optim.AdamW(model.parameters(), lr=2.5e-5, betas=(0.9, 0.95), foreach=False)


def _update(metrics, model, inputs, optimizer, limit, accelerator):
    loss, _ = model(inputs)
    loss.backward()
    metrics.loss = loss.item()
    metrics.grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), limit).item()
    optimizer.step()
    optimizer.zero_grad()
    return metrics, {}


class TestReference(unittest.TestCase):
    """External trainers must be selected explicitly and provide complete observations."""

    def test_plans(self):
        for model in MODELS:
            for track in ("reference", "native"):
                plan = yaml.safe_load((CONFIGS / track / f"{model}.yaml").read_text())
                for name in plan["implementations"]:
                    support(plan, name)
                with self.assertRaises(ValueError):
                    support(plan, "lerobot_step" if model in ("openwam_alpha", "cosmos3_edge") else "openwam_step")

    def test_cosmos3_native_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("scripts/train.py", "data/OpenWAM-LIBERO/meta/conversion.json",
                         "hf_weights/Cosmos3-Edge/transformer/config.json"):
                file = root / name
                file.parent.mkdir(parents=True, exist_ok=True)
                file.touch()
            plan = yaml.safe_load((CONFIGS / "native/cosmos3_edge.yaml").read_text())
            with patch.dict("os.environ", {"ASSET_ROOT": tmp, "OPENWAM_ROOT": tmp}):
                _, argv = wan_native.command(plan, "openwam", root)
                _, original = wan_native.command(dict(plan, lr_mode="native"), "openwam", root)
            self.assertIn("model=single_system", argv)
            self.assertIn("model/video_backbone=cosmos3_edge", argv)
            self.assertIn("training.lr_scheduler=null", argv)
            self.assertNotIn("training.lr_scheduler=null", original)
            self.assertFalse(any("finetune_ckpt_path" in arg for arg in argv))

    def test_matched(self):
        plan = yaml.safe_load((CONFIGS / "reference/pi05.yaml").read_text())
        plan["hardware"]["device"] = "cpu"
        plan["measurement"].update(warmup=0, updates=2, repeats=1)
        plan["loader"] = {"prefetch_factor": 2}
        acc = SimpleNamespace(device=torch.device("cpu"), num_processes=1, sync_gradients=True,
                              optimizer_step_was_skipped=False)
        modules = {"lerobot.scripts.lerobot_train": SimpleNamespace(update_policy=_update),
                   "accelerate": SimpleNamespace(Accelerator=lambda **kw: acc)}
        # Restore only the two stubs. AdamW lazily registers Torch operators on first use.
        for name, module in modules.items():
            if name in sys.modules:
                self.addCleanup(sys.modules.__setitem__, name, sys.modules[name])
            else:
                self.addCleanup(sys.modules.pop, name, None)
            sys.modules[name] = module
        with tempfile.TemporaryDirectory() as temp, \
                patch.object(world, "get_model", return_value=_Recipe), patch.object(world, "check_assets"):
            root = Path(temp)
            for name, part in zip(plan["implementations"], ("reference", "candidate")):
                folder = root / part
                folder.mkdir()
                data = world.run(plan, name, folder, diagnostic=True)
                (folder / "rank-0.json").write_text(json.dumps(data))
            rows = compare(plan, root, plan["implementations"], 1e-6, 1e-6)
            self.assertEqual(len(rows), 2)
            self.assertTrue(all(row["gradient_samples"] and row["changed_samples"] for row in rows))

    def test_native_window(self):
        plan = yaml.safe_load((CONFIGS / "native/openwam_alpha.yaml").read_text())
        plan["measurement"].update(warmup=1, updates=2)

        class Accelerator:
            device = torch.device("cuda")
            num_processes = gradient_accumulation_steps = 1
            sync_gradients = True
            optimizer_step_was_skipped = False

            def prepare(self, *args):
                return args

            def backward(self, loss):
                pass

        def launch():
            acc = Accelerator()
            parameter = torch.nn.Parameter(torch.ones(1))
            parameter.grad = torch.ones_like(parameter)
            items = [[dict(action_mask=torch.ones(1), video_mask=torch.ones(1), value=i)] for i in (1, 2, 3)]
            _, opt, loader = acc.prepare(None, torch.optim.AdamW([parameter]), items)
            for batch in loader:
                acc.backward(torch.tensor(float(batch[0]["value"])))
                opt.step()

        plan["hardware"]["device"] = "cuda"
        with patch.object(torch, "cuda", MagicMock()):
            record, losses = wan_native.observe(launch, Accelerator, plan)
            self.assertEqual(record["global_samples"], [1, 1])
            self.assertEqual(losses, [1, 2, 3])
            Accelerator.optimizer_step_was_skipped = True
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                wan_native.observe(launch, Accelerator, plan)
