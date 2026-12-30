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

from benchmarks.training.accuracy import compare_native, native_progress
from benchmarks.training.adapters import lerobot, world
from benchmarks.training.native_trace import Trace, upstream
from benchmarks.training.prepare_pi05 import link_dataset
from benchmarks.training.suite import CONFIGS, _rows
from benchmarks.training.trajectory import Trajectory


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

    def test_pi05_dataset_overlay(self):
        source = self.root / "original"
        meta = source / "meta"
        meta.mkdir(parents=True)
        (source / "data").mkdir()
        stats = {key: {"mean": [1.0]} for key in ("observation.state", "action")}
        quantiles = {key: {"q01": [0.0], "q99": [2.0]} for key in stats}
        (meta / "stats.json").write_text(json.dumps(stats))
        (meta / "pi05_stats.json").write_text(json.dumps(quantiles))
        target = self.root / "view"
        link_dataset(source, target)
        self.assertTrue((target / "data").samefile(source / "data"))
        self.assertEqual(json.loads((meta / "stats.json").read_text()), stats)
        result = json.loads((target / "meta/stats.json").read_text())
        for key, fields in stats.items():
            self.assertEqual(result[key], fields | quantiles[key])
        stats["action"]["q01"] = [-1.0]
        (meta / "stats.json").write_text(json.dumps(stats))
        with self.assertRaisesRegex(ValueError, "action.q01"):
            link_dataset(source, self.root / "invalid")

    def test_pi05_runtime(self):
        class NativeAccelerator:
            def prepare(self, *args, device_placement=None):
                return device_placement

        def build(cfg, policy):
            self.assertFalse(head.weight.requires_grad)
            return torch.optim.AdamW(head.parameters(), foreach=True), cfg.scheduler

        native = SimpleNamespace(make_optimizer_and_scheduler=build)
        head = torch.nn.Linear(2, 1)
        embedding = torch.nn.Embedding(2, 2)
        lm_head = torch.nn.Linear(2, 2, bias=False)
        language = SimpleNamespace(embed_tokens=embedding)
        paligemma = SimpleNamespace(lm_head=lm_head, model=SimpleNamespace(language_model=language),
                                    tie_weights=lambda **kw: setattr(lm_head, "weight", embedding.weight))
        expert = SimpleNamespace(gemma_expert=SimpleNamespace(lm_head=head), paligemma=paligemma)
        policy = SimpleNamespace(model=SimpleNamespace(paligemma_with_expert=expert))
        cls = SimpleNamespace(use_native_pretrained_loader=False)
        acc = NativeAccelerator()
        with lerobot._pi05_runtime(native, cls, NativeAccelerator):
            self.assertTrue(cls.use_native_pretrained_loader)
            with self.assertRaisesRegex(ValueError, "embedding and LM head differ"):
                native.make_optimizer_and_scheduler(SimpleNamespace(scheduler=None), policy)
            lm_head.load_state_dict(embedding.state_dict())
            optimizer, _ = native.make_optimizer_and_scheduler(SimpleNamespace(scheduler=None), policy)
            self.assertIs(lm_head.weight, embedding.weight)
            self.assertFalse(optimizer.param_groups[0]["foreach"])
            loader = torch.utils.data.DataLoader(range(8), shuffle=True)
            self.assertEqual(acc.prepare(policy, optimizer, loader, None), [None, None, False, None])
            self.assertEqual(list(loader.batch_sampler.sampler), list(range(8)))
            self.assertIsNone(acc.prepare(policy))
        self.assertFalse(cls.use_native_pretrained_loader)
        self.assertIs(native.make_optimizer_and_scheduler, build)
        self.assertIsNone(acc.prepare(policy, optimizer, [], None))

    def test_trajectory_observes_scheduled_lr(self):
        """The probe must see the actual rates for each group and leave the update unchanged."""
        a, b = (torch.nn.Parameter(torch.ones(1)) for _ in range(2))
        optimizer = torch.optim.SGD([dict(params=[a], lr=0.2), dict(params=[b], lr=0.4)])
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
        optimizer.step()
        scheduler.step()
        with ExitStack() as stack:
            trace = Trajectory(self.plan, self.root, stack)
            trace.inputs = trace.losses = {"value": 1}
            trace.names, trace.parameters = ["a", "b"], [a, b]
            trace.params = {id(a): "a", id(b): "b"}
            stack.enter_context(optimizer.register_step_pre_hook(trace.before_step))
            (a + b).sum().backward()
            optimizer.step()
            self.assertEqual(trace.probes["rates"], [0.1, 0.2])
            torch.testing.assert_close(torch.cat([a, b]), torch.tensor([0.9, 0.8]))
            self.assertEqual([g["lr"] for g in optimizer.param_groups], [0.1, 0.2])

    def test_zero_lr_warmup(self):
        from benchmarks.training.evidence import Inconclusive

        names = self.plan["implementations"]
        for name, role in zip(names, ("reference", "candidate")):
            folder = self.root / role
            folder.mkdir()
            config = dict(model="pi05", backend=name, devices=1, strategy="single", seed=self.plan["seed"],
                          global_batch=1, micro=1, accumulation=1, steps=2)
            record = dict(rank=0, steps=2, scope="independent_pipeline")
            (folder / "rank-0.json").write_text(json.dumps(dict(
                environment=dict(device="cpu"), effective_config=config, record=record)))
            with (folder / "trace-0.jsonl").open("w") as stream:
                for step in (1, 2):
                    lr = 0. if step == 1 else 0.1
                    probe = dict(lr=lr, dtype="float32", shape=[1], initial=[1.], grad=[1.],
                                 moments=dict(exp_avg=[0.1], exp_avg_sq=[0.01]), final=[1. - lr], delta=[-lr],
                                 full=dict(before="a", after="b" if lr else "a", grad="g", moments="m"))
                    row = dict(role=role, metrics=dict(step=step, grad_norm=1., loss=1.), probes={"p": probe},
                               inactive={}, frozen={}, work=dict(action_steps=1), sources=[dict(episode=0, frame=step)],
                               inputs={"x": 1}, rng={"seed": 1})
                    print(json.dumps(row), file=stream)
        compare_native(self.plan, self.root, names, {}, 0, 0)
        for role in ("reference", "candidate"):
            path = self.root / role / "trace-0.jsonl"
            lines = path.read_text().splitlines()
            row = json.loads(lines[0])
            row["metrics"]["step"] = 2
            path.write_text(lines[0] + "\n" + json.dumps(row))
        with self.assertRaises(Inconclusive):
            compare_native(self.plan, self.root, names, {}, 0, 0)

    def test_independent_readers(self):
        native = self.root / "reference"
        candidate = self.root / "candidate"
        native.mkdir()
        candidate.mkdir()
        torch.manual_seed(42)
        policy = Policy(3, 1)
        optimizer = torch.optim.AdamW(policy.parameters(), lr=2.5e-5, foreach=False)
        # A tracing hook must not substitute initial_lr for the effective update rate.
        optimizer.param_groups[0]["initial_lr"] = 0.25
        dataset = [dict(episode_index=0, frame_index=i, pixels=torch.ones(3) * (i + 1)) for i in range(4)]
        with upstream(self.plan, native, Accelerator) as trace:
            _, _, loader = Accelerator().prepare(policy, optimizer, torch.utils.data.DataLoader(dataset, shuffle=True))
            for batch in loader:
                trace.source(batch)
                loss, _ = policy(batch["pixels"])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                optimizer.step()
                self.assertEqual(trace.probes["weight"]["lr"], 2.5e-5)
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
        # A partial final write must neither fail the run nor advance the reader.
        live = {}
        poll = native_progress(self.plan, self.root, live, 1e-6, 1e-6)
        path.write_text(lines[0] + "\n" + lines[1][:20])
        poll()
        poll()
        self.assertEqual(live["observations"], report["observations"][:1])
        changed = json.loads(lines[1])
        changed["probes"]["weight"]["grad"][0] += 1
        path.write_text(lines[0] + "\n" + json.dumps(changed) + "\n")
        with self.assertRaisesRegex(ValueError, "step 2"):
            poll()
        self.assertEqual(live["status"], "mismatch")
        progress = (self.root / "progress.jsonl").read_text().splitlines()
        self.assertEqual(len(progress), 2)
        self.assertEqual(json.loads(progress[1])["differences"][0]["field"], "grad")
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
            if key == "sources":
                rows = list(_rows(self.plan, report, {}))
                self.assertEqual([row["first_difference_frame"] for row in rows], [1, 2])
                self.assertEqual(rows[0]["first_difference_step"], 2)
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

    def test_fastwam_retry_before_prefetch(self):
        """The source of a failed transform must not shift all subsequent windows."""
        class Reader:
            def __getitem__(self, index):
                return dict(episode_index=7, frame_index=index)

        class Dataset:
            def __init__(self):
                self.lerobot_dataset = SimpleNamespace(multi_dataset=Reader())

            def __len__(self):
                return 10

            def __getitem__(self, index):
                reader = self.lerobot_dataset.multi_dataset
                item = reader[index]
                return reader[8] if index == 0 else item

        self.plan["model"] = "fastwam"
        with ExitStack() as stack:
            trace = Trace(self.plan, self.root, stack)
            loader = torch.utils.data.DataLoader(Dataset(), shuffle=True)
            trace.loader(loader)
            iterator = iter(loader)
            next(iterator)
            next(iterator)
            self.assertEqual([row["frame"] for row in trace.sources], [8, 1])

    def test_wam_updates(self):
        """Observe raw and encoded inputs across the independent WAM forward boundaries."""
        class Wam(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.mot = torch.nn.Linear(1, 1)
                self.proprio_encoder = torch.nn.Linear(1, 1)

            def prepare_inputs(self, items):
                return self.build_inputs(items[0])

            def build_inputs(self, sample):
                return dict(actions=sample["action"], states=sample["proprio"])

            def compute_loss(self, actions, states, lambda_video=1., lambda_action=1.):
                video = self.mot(actions).square().mean()
                action = self.proprio_encoder(states).square().mean()
                return dict(loss=video + action, loss_video=video, loss_action=action)

            def training_loss(self, sample):
                result = self.compute_loss(**self.build_inputs(sample))
                return result.pop("loss"), result

            def forward(self, sample):
                return self.training_loss(sample)

        class Joint(torch.nn.Module):
            video_weight = action_weight = 1.

            def __init__(self, policy):
                super().__init__()
                self.architecture = policy

            def forward(self, inputs):
                result = self.architecture.compute_loss(**inputs)
                return result.pop("loss"), result

        from benchmarks.training.native_trace import world_trace

        sample = {k: torch.ones(1, 1) for k in ("video", "action", "proprio", "action_is_pad", "image_is_pad",
                                               "action_mask", "proprio_mask", "video_mask")}
        sample["prompt"] = "task"
        for name in ("fastwam", "openwam_alpha"):
            plan = yaml.safe_load((CONFIGS / f"native/{name}.yaml").read_text())
            plan["hardware"]["device"] = "cpu"
            plan["measurement"].update(warmup=0, updates=2, repeats=1)
            root = self.root / name
            for part, impl in zip(("reference", "candidate"), plan["implementations"]):
                folder = root / part
                folder.mkdir(parents=True)
                torch.manual_seed(42)
                policy = Wam()
                optimizer = torch.optim.AdamW(policy.parameters())
                model = policy if name == "fastwam" else Joint(policy)
                source = dict(episode=0, frame=0)

                def update():
                    if name == "fastwam":
                        fn = model if part == "candidate" else policy.training_loss
                        loss, _ = fn(sample)
                    else:
                        inputs = policy.prepare_inputs([sample])
                        if part == "reference":
                            loss = policy.compute_loss(**inputs, lambda_video=1., lambda_action=1.)["loss"]
                        else:
                            loss, _ = model(inputs)
                    loss.backward()
                    optimizer.step()
                    optimizer.zero_grad()
                    return dict(source_windows=[source.copy()])

                if part == "reference":
                    with ExitStack() as stack:
                        trace = Trace(plan, folder, stack)
                        trace.attach(policy, optimizer)
                        for step in range(2):
                            source["frame"] = step
                            trace.sources = update()["source_windows"]
                            trace.finish()
                        record = trace.record()
                else:
                    def candidate():
                        row = update()
                        source["frame"] += 1
                        return row

                    trainer = SimpleNamespace(model=model, recipe=SimpleNamespace(policy=policy),
                                              optimizer=optimizer, update=candidate)
                    record = world_trace(trainer, plan, folder)
                config = dict(model=name, backend=impl, strategy="single", devices=1, seed=42, micro=1,
                              global_batch=1, accumulation=1, steps=2)
                data = dict(record=record, effective_config=config, environment=dict(device="cpu"))
                (folder / "rank-0.json").write_text(json.dumps(data))
            report = dict(status="sampled_match")
            compare_native(plan, root, plan["implementations"], report, 0, 0)
            self.assertFalse(report["differences"])
            rows = list(_rows(plan, report, {}))
            for key in ("last_loss_action", "last_loss_video"):
                self.assertGreater(rows[0][key], 0)
                self.assertEqual(rows[0][key], rows[1][key])
