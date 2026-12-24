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

"""Independent reader and optimizer diagnostics on CPU, without external assets."""

import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import yaml

from benchmarks.training.accuracy import compare_native
from benchmarks.training.adapters import world
from benchmarks.training.native_trace import Trace, upstream
from benchmarks.training.suite import CONFIGS


class Policy(torch.nn.Linear):
    def forward(self, inputs):
        return super().forward(inputs).square().mean(), {}


class Objective(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.policy = Policy(3, 1)

    def forward(self, inputs):
        return self.policy(inputs)


class Candidate:
    count_name = "action_steps"

    def __init__(self, config, device):
        self.dataset = [dict(episode_index=0, frame_index=i) for i in range(4)]
        self.model = Objective()

    def batch(self, samples):
        frame = samples[0]["frame_index"]
        return torch.full((1, 3), 1.0 + frame), 1

    def optimizer(self, model):
        return torch.optim.AdamW(model.parameters(), lr=2.5e-5, foreach=False)


class Accelerator:
    def prepare(self, *args):
        return args

    def unwrap_model(self, model):
        return model


class TestNative(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.plan = yaml.safe_load((CONFIGS / "native/pi05.yaml").read_text())
        self.plan["hardware"]["device"] = "cpu"
        self.plan["measurement"].update(warmup=0, updates=2, repeats=1)

    def test_independent_readers(self):
        native = self.root / "reference"
        candidate = self.root / "candidate"
        native.mkdir()
        candidate.mkdir()
        torch.manual_seed(42)
        policy = Policy(3, 1)
        optimizer = torch.optim.AdamW(policy.parameters(), lr=2.5e-5, foreach=False)
        dataset = [dict(episode_index=0, frame_index=i, pixels=torch.ones(3) * (i + 1)) for i in range(4)]
        with upstream(self.plan, native, Accelerator) as trace:
            _, _, loader = Accelerator().prepare(policy, optimizer, torch.utils.data.DataLoader(dataset, shuffle=True))
            for batch in loader:
                trace.source(batch)
                loss, _ = policy(batch["pixels"])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
                trace.finish()
                if trace.steps == 2:
                    break
            record = trace.record()
        with patch.object(world, "check_assets"), patch.object(world, "get_model", return_value=Candidate):
            actual = world.run(self.plan, "torch", candidate, diagnostic=True)
        (candidate / "rank-0.json").write_text(json.dumps(actual))
        actual["effective_config"]["backend"] = "lerobot"
        actual["record"] = record
        (native / "rank-0.json").write_text(json.dumps(actual))
        names = self.plan["implementations"]
        report = {}
        compare_native(self.plan, self.root, names, report, 1e-6, 1e-6)
        self.assertEqual(report["differences"], [])
        path = candidate / "trace-0.jsonl"
        lines = path.read_text().splitlines()
        for key in ("sources", "inputs", "grad", "moments", "lr"):
            row = json.loads(lines[1])
            if key == "sources":
                row[key][0]["frame"] += 1
            elif key == "inputs":
                row[key]["model"]["sha256"] = "wrong"
            elif key == "grad":
                row["probes"]["weight"]["grad"][0] += 1
            elif key == "lr":
                row["probes"]["weight"]["lr"] *= 2
            else:
                row["probes"]["weight"]["moments"]["exp_avg"][0] += 1
            path.write_text(lines[0] + "\n" + json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "step 2"):
                compare_native(self.plan, self.root, names, report, 1e-6, 1e-6)
            self.assertEqual(report["differences"][0]["field"], key)
        path.write_text(lines[0] + "\n")
        with self.assertRaises(ValueError):
            compare_native(self.plan, self.root, names, report, 1e-6, 1e-6)

    def test_zero_groups(self):
        """A single native update can call Adam separately on several flat FP32 groups."""
        policy = Policy(3, 1)
        groups = [[policy.weight], [policy.bias]]
        flats = [p.detach().view(-1) for p in policy.parameters()]
        masters = [torch.nn.Parameter(flat.clone()) for flat in flats]
        zero = SimpleNamespace(bit16_groups=groups, bit16_groups_flat=flats,
                               single_partition_of_fp32_groups=masters)
        optimizer = torch.optim.AdamW([dict(params=[p]) for p in masters])
        with ExitStack() as stack:
            trace = Trace(self.plan, self.root, stack)
            trace.attach(policy, optimizer, zero)
            trace.source(dict(episode_index=0, frame_index=0))
            policy(torch.ones(1, 3))
            original = optimizer.param_groups
            for group, master, flat in zip(original, masters, flats):
                optimizer.param_groups = [group]
                master.grad = torch.ones_like(master)
                optimizer.step()
                flat.copy_(master.detach())
            optimizer.param_groups = original
            trace.finish()
            self.assertEqual(trace.steps, 1)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                trace.record()
