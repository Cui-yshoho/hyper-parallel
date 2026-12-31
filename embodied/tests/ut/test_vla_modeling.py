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



"""Guard the VLA training boundary, both checkpoint formats and LIBERO supervision."""

import ast
import copy
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from benchmarks.training.evidence import training_parameters
from embodied import checkpoint
from embodied.config import load_config
from embodied.distributed.backend import Backend
from embodied.evaluation.vla_libero import ActionPolicy


class ModelingTest(unittest.TestCase):
    """Use small CPU tensors so the suite needs no model snapshots or simulation."""

    def test_policy_import_boundary(self):
        root = Path(checkpoint.__file__).parent
        for path in root.rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                elif isinstance(node, ast.Import):
                    names = [item.name for item in node.names]
                else:
                    continue
                for name in names:
                    if "evaluation" not in path.parts:
                        self.assertNotIn(name.split(".")[0], {"lerobot", "openpi", "gr00t", "cosmos_framework",
                                                               "openwam", "fastwam"}, str(path))

    def test_model_options(self):
        for name in ("pi05", "groot_n17"):
            cfg = load_config(name, [])
            self.assertFalse(cfg["model_args"]["activation_checkpointing"])
            self.assertFalse(cfg["model_args"]["shard_blocks"])
            for options in (["model_args.activation_checkpointing=1"], ["model_args.shard_blocks=always"],
                            ["distributed.strategy=ddp", "model_args.shard_blocks=true"]):
                with self.assertRaises(ValueError):
                    load_config(name, options)

    def test_legacy_training_state(self):
        for name, prefix in (("pi05", "policy.model."), ("groot_n17", "_groot_model.")):
            cfg = load_config(name, ["distributed.device=cpu"])
            backend = Backend(cfg["distributed"])
            model = torch.nn.Linear(3, 2)
            optimizer = torch.optim.AdamW(model.parameters())
            model(torch.ones(1, 3)).sum().backward()
            optimizer.step()
            before = copy.deepcopy(model.state_dict())
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "step-1"
                checkpoint.save(path, cfg, backend, model, optimizer, 1)
                state_file = path / "rank-0.pt"
                payload = torch.load(state_file, weights_only=True)
                payload["model"] = {prefix + k: v for k, v in before.items()}
                torch.save(payload, state_file)
                with torch.no_grad():
                    model.weight.zero_()
                self.assertEqual(checkpoint.restore(path, cfg, backend, model, optimizer), 1)
                self.assertTrue(torch.equal(model.weight, before["weight"]))
                payload["model"][prefix + "bias"] = torch.ones(3)
                torch.save(payload, state_file)
                with torch.no_grad():
                    model.weight.zero_()
                with self.assertRaisesRegex(ValueError, "mismatch for bias"):
                    checkpoint.restore(path, cfg, backend, model, optimizer)
                self.assertEqual(model.weight.count_nonzero().item(), 0)
                payload["model"]["bias"] = payload["model"].pop(prefix + "bias")
                torch.save(payload, state_file)
                with self.assertRaises(ValueError):
                    checkpoint.restore(path, cfg, backend, model, optimizer)

    def test_groot_resume_checks_processor_and_mapping(self):
        cfg = load_config("groot_n17", ["distributed.device=cpu"])
        backend = Backend(cfg["distributed"])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cfg["pretrained"] = str(root)
            cfg["model_args"]["processor_path"] = str(root / "processor")
            (root / "processor").mkdir()
            mapping = root / "embodiment_id.json"
            processor = root / "processor/config.json"
            mapping.write_text("{}")
            processor.write_text("{}")
            original = checkpoint.signature(cfg, backend)
            for descriptor in (mapping, processor):
                descriptor.write_text('{"changed": true}')
                self.assertNotEqual(original, checkpoint.signature(cfg, backend))
                descriptor.write_text("{}")
            for field in ("shard_blocks", "activation_checkpointing"):
                cfg["model_args"][field] = True
                self.assertNotEqual(original, checkpoint.signature(cfg, backend))
                cfg["model_args"][field] = False

    def test_external_names_are_only_for_evidence(self):
        model = torch.nn.Linear(3, 2)
        model.weight_prefix = "model."
        self.assertEqual(set(training_parameters(model)), {"model.weight", "model.bias"})
        self.assertEqual(set(model.state_dict()), {"weight", "bias"})

    def test_action_queue(self):
        model = torch.nn.Linear(1, 1)
        model.config = {"type": "pi05", "n_action_steps": 2}
        model.processor = torch.nn.Identity()
        model.processor.decode = lambda chunk: chunk
        model.predict_action_chunk = lambda _: torch.arange(21.).view(1, 3, 7)
        policy = ActionPolicy(model)
        canonical = SimpleNamespace(canonical_observation=lambda obs: obs)
        with patch.dict(sys.modules, {"lerobot.sim.integrations.libero": canonical}):
            a = policy.act({}, "task")
            b = policy.act({}, "task")
            self.assertEqual((a[0], b[0]), (0., 7.))
            self.assertEqual(a[-1], -1.)
            self.assertTrue(np.array_equal(a, policy.act({}, "task")))
            policy.reset()
            self.assertTrue(np.array_equal(a, policy.act({}, "task")))

    @unittest.skipUnless(all(find_spec(k) for k in ("cv2", "safetensors", "transformers")),
                         "GR00T image and text processing dependencies required")
    def test_groot_padding_and_controller(self):
        from embodied.models.groot_n17.processor import Processor

        pre = Processor.__new__(Processor)
        pre.packing = dict(state_dropout_prob=0., max_state_dim=10, max_action_dim=9, action_horizon=4,
                           valid_action_horizon=3, embodiment_mapping={"libero_sim": 2}, embodiment_tag="libero_sim")
        pre.training = False
        pre.stats = {f"{k}.{bound}": torch.full((size,), v) for k, size in (("action", 7), ("observation.state", 8))
                     for bound, v in (("min", 0.), ("max", 1.))}
        pre._encode = lambda *_: {}
        cameras = {"observation.images." + name: torch.zeros(1, 3, 16, 16) for name in ("image", "wrist_image")}
        sample = {**cameras, "task": ["Pick!"], "observation.state": torch.zeros(1, 8),
                  "action": torch.ones(1, 3, 7), "action_is_pad": torch.tensor([[False, False, True]])}
        batch = pre(sample)
        self.assertEqual(batch["language"], ["pick"])
        self.assertEqual(batch["action"].shape, (1, 4, 9))
        self.assertTrue(torch.equal(batch["action_mask"], batch["action"]))
        self.assertEqual(batch["action_mask"].sum().item(), 14)
        self.assertEqual(pre.decode(batch["action"][0, 0, :7])[-1].item(), -1.)
        self.assertEqual(pre.decode(-batch["action"][0, 0, :7])[-1].item(), 1.)
