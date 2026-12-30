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

"""Offline checks for the sharded DROID executor integration."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch


class TestCosmosNano(unittest.TestCase):
    """Exercise the interface without requiring NVIDIA's runtime."""

    def test_flow_loss(self):
        """The clean frame contributes to the divisor, padded action channels never contribute."""
        from embodied.models.cosmos3_nano.network import flow_loss

        prediction = torch.ones(2, 10, requires_grad=True)
        target = torch.zeros(3, 10)
        target[0] = 99
        target[:, 8:] = 42
        loss = flow_loss(prediction, target, channels=8)
        torch.testing.assert_close(loss, torch.tensor(2 / 3))
        loss.backward()
        expected = torch.zeros_like(prediction)
        expected[:, :8] = 2 / (3 * 8)
        torch.testing.assert_close(prediction.grad, expected)

    def test_materialization_and_reload(self):
        """Exercise both checkpoint kinds after to_empty, including nonpersistent frequencies."""
        from benchmarks.training.adapters.cosmos_droid import initialize_and_restore

        class Network(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.action2llm = torch.nn.Linear(1, 1, bias=False)
                self.shared = torch.nn.Linear(1, 1, bias=False)
                for name in ("inv_freq", "_timestep_frequencies"):
                    self.register_buffer(name, torch.zeros(2), persistent=False)

            def init_weights(self, buffer_device):
                self.action2llm.weight.data.fill_(3)
                self.inv_freq = torch.tensor([1., 0.125], device=buffer_device)
                self._timestep_frequencies = torch.tensor([1., 0.25], device=buffer_device)

        model = Network().to_empty(device="cpu")
        pipeline = SimpleNamespace(net=model, config=SimpleNamespace(ema=SimpleNamespace(enabled=False)))

        def load(state, checkpoint_id):
            for value in state.values():
                value.fill_(7)

        with TemporaryDirectory() as directory, patch("torch.distributed.checkpoint.load", side_effect=load):
            root = Path(directory)
            signature = initialize_and_restore(pipeline, root, ["action2llm"])
            self.assertEqual(set(signature), {"inv_freq", "_timestep_frequencies"})
            self.assertEqual(model.action2llm.weight.item(), 3)
            self.assertEqual(model.shared.weight.item(), 7)
            self.assertEqual(set(model.state_dict()), {"action2llm.weight", "shared.weight"})
            with self.assertWarnsRegex(RuntimeWarning, "Unverified Nano export"):
                initialize_and_restore(pipeline, root, trained=True)
            self.assertEqual(model.action2llm.weight.item(), 7)
            model.to_empty(device="cpu")
            manifest = root / "frequencies.json"
            manifest.write_text(json.dumps(signature))
            self.assertEqual(initialize_and_restore(pipeline, root, trained=True), signature)
            self.assertTrue(torch.equal(model.inv_freq, torch.tensor([1., 0.125])))
            self.assertTrue(torch.equal(model._timestep_frequencies, torch.tensor([1., 0.25])))
            manifest.write_text(json.dumps(dict(signature, inv_freq="mismatch")))
            with self.assertRaisesRegex(ValueError, "differ"):
                initialize_and_restore(pipeline, root, trained=True)

    def test_invalid_frequencies(self):
        """Reject missing, uninitialized and incorrectly cast rotary or timestep buffers."""
        from embodied.models.cosmos3_nano.network import frequency_signature

        net = torch.nn.Module()
        net.register_buffer("inv_freq", torch.tensor([1., 0.1]), persistent=False)
        with self.assertRaisesRegex(ValueError, "both"):
            frequency_signature(net)
        for values in (torch.zeros(2), torch.tensor([1., float("nan")]), torch.ones(2, dtype=torch.bfloat16)):
            net.register_buffer("_timestep_frequencies", values, persistent=False)
            with self.assertRaisesRegex(ValueError, "Invalid"):
                frequency_signature(net)

    def test_terminal_probability_is_training_only(self):
        """A structured flow config permits reassignment but not removal of its fields."""
        from benchmarks.training.nano_spatial import training_update

        class Flow:
            video_terminal_noise_prob = 0.0

            def __delattr__(self, name):
                raise AssertionError(f"Cannot delete structured field {name}")

        flow = Flow()
        trainer = SimpleNamespace(update=lambda: flow.video_terminal_noise_prob)
        self.assertEqual(training_update(trainer, flow, 0.25), 0.25)
        self.assertEqual(flow.video_terminal_noise_prob, 0.0)

        def abort():
            self.assertEqual(flow.video_terminal_noise_prob, 0.5)
            raise RuntimeError("Interrupted")

        trainer.update = abort
        with self.assertRaisesRegex(RuntimeError, "Interrupted"):
            training_update(trainer, flow, 0.5)
        self.assertEqual(flow.video_terminal_noise_prob, 0.0)

    def test_nano_history(self):
        """An additional stage must neither replay earlier positions nor borrow a different split."""
        from benchmarks.training.nano_spatial import nano_history

        with TemporaryDirectory() as directory:
            base, stage = Path(directory) / "base", Path(directory) / "stage"
            values = dict(loss=2., loss_action=0.1, loss_video=1.)
            for index, folder in enumerate((base, stage)):
                folder.mkdir()
                spec = dict(held_out=[{"index": 16}], sample_offset=index * 8,
                            warm_start=str(base) if index else None)
                (folder / "spec.json").write_text(json.dumps(spec))
                rows = [dict(source_windows=[{"index": i} for i in range(start, start + 4)])
                        for start in (index * 8, index * 8 + 4)]
                (folder / "training.jsonl").write_text("\n".join(map(json.dumps, rows)))
            with patch("benchmarks.training.policy_report.audit_curve",
                       return_value=dict(steps=2, validation=[values, values])):
                self.assertEqual(nano_history(stage)[1], set(range(16)))
                (stage / "training.jsonl").write_text((base / "training.jsonl").read_text())
                with self.assertRaisesRegex(ValueError, "Repeated"):
                    nano_history(stage)
                (stage / "spec.json").write_text(json.dumps(dict(spec, warm_start=str(stage))))
                with self.assertRaisesRegex(ValueError, "Circular"):
                    nano_history(stage)

    def test_validation_pins_diffusion_time_and_restores_training_iteration(self):
        """Seeding global RNG alone does not control the upstream per-iteration sampler."""
        from benchmarks.training.nano_spatial import validate_nano

        class Model(torch.nn.Module):
            iteration = 1100
            executor = SimpleNamespace(_record_optimizer_window_modality_activity=lambda: None)

            def forward(self, sample):
                return torch.tensor(self.iteration + sample.pop("value")), {}

        trainer = SimpleNamespace(model=Model(), step=100, backend=SimpleNamespace(api=torch, gather=lambda x: [x]))
        windows = [({"index": 5}, {"value": 3}, 1)]
        first = validate_nano(trainer, windows, 1000)
        self.assertEqual(trainer.model.iteration, 1100)
        trainer.model.iteration = 1200
        self.assertEqual(validate_nano(trainer, windows, 1000), first)
        self.assertEqual(first["loss"], 1003)
        self.assertEqual(trainer.model.iteration, 1200)
        self.assertTrue(trainer.model.training)

    def test_trained_restore_includes_action_head(self):
        """A warm start must ignore exclusions intended only for the base checkpoint."""
        from benchmarks.training.adapters.cosmos_droid import restore

        pipeline = SimpleNamespace(net=torch.nn.Module(), config=SimpleNamespace(ema=SimpleNamespace(enabled=False)))
        pipeline.net.action2llm = torch.nn.Linear(3, 2, bias=False)
        pipeline.net.shared = torch.nn.Linear(3, 2, bias=False)

        def load(state, checkpoint_id):
            self.assertEqual(set(state), {"net.shared.weight", "net.action2llm.weight"})
            self.assertEqual(checkpoint_id, Path("trained/model"))
            state["net.action2llm.weight"].fill_(2)

        with patch("torch.distributed.checkpoint.load", side_effect=load):
            restore(pipeline, Path("trained"), ["action2llm"], trained=True)
        self.assertTrue((pipeline.net.action2llm.weight == 2).all())

    def test_packed_rank_assignment(self):
        """Avoid accidental reshuffling of already partitioned NVIDIA windows."""
        from benchmarks.training.adapters.cosmos_droid import PackedWindows

        with patch("torch.distributed.get_rank", return_value=3), \
                patch("torch.distributed.get_world_size", return_value=8):
            windows = PackedWindows(["first", "second"], 2)
            self.assertEqual(len(windows), 16)
            with self.assertRaises(IndexError):
                windows[0]
            self.assertEqual(windows[3], "first")
            self.assertEqual(windows[11], "second")
            with self.assertRaises(IndexError):
                windows[19]

    def test_base_restore_keeps_action_initialization(self):
        """Load all shared layers and keep newly initialized action weights untouched."""
        from benchmarks.training.adapters.cosmos_droid import restore

        pipeline = SimpleNamespace(net=torch.nn.Module(), config=SimpleNamespace(ema=SimpleNamespace(enabled=False)))
        pipeline.net.action2llm = torch.nn.Linear(3, 2, bias=False)
        pipeline.net.shared = torch.nn.Linear(3, 2, bias=False)
        head = pipeline.net.action2llm.weight.detach().clone()

        def load(state, checkpoint_id):
            self.assertEqual(set(state), {"net.shared.weight"})
            self.assertEqual(checkpoint_id, Path("checkpoint/model"))
            state["net.shared.weight"].fill_(1)

        with patch("torch.distributed.checkpoint.load", side_effect=load):
            restore(pipeline, Path("checkpoint"), ["action2llm"])
        torch.testing.assert_close(pipeline.net.action2llm.weight, head)
        torch.testing.assert_close(pipeline.net.shared.weight, torch.ones_like(head))

    def test_attention_segments(self):
        """A short packed sample cannot attend to any key in the following window."""
        import sys
        from benchmarks.training.adapters.cosmos_npu import attention

        def fake_attention(q, k, v, heads, layout, **kwargs):
            self.assertEqual((heads, layout), (2, "BSND"))
            self.assertIsNone(kwargs["atten_mask"])
            return (v.mean(1, keepdim=True).expand_as(q),)

        q = torch.zeros(1, 3, 2, 4)
        k = torch.zeros(1, 5, 2, 4)
        values = torch.arange(5.0).reshape(1, 5, 1, 1).expand_as(k)
        with patch.dict(sys.modules, torch_npu=SimpleNamespace(npu_fusion_attention=fake_attention)):
            result = attention(q, k, values, cumulative_seqlen_Q=torch.tensor([0, 1, 3]),
                               cumulative_seqlen_KV=torch.tensor([0, 2, 5]))
            torch.testing.assert_close(result[0, :, 0, 0], torch.tensor([0.5, 3., 3.]))
            with self.assertRaisesRegex(ValueError, "boundaries"):
                attention(q, k, values, cumulative_seqlen_Q=torch.tensor([0, 1, 2]),
                          cumulative_seqlen_KV=torch.tensor([0, 2, 5]))
            with self.assertRaisesRegex(ValueError, "single-sample"):
                attention(q, k, values, is_causal=True)

    def test_identical_ranks_do_not_pass_the_gate(self):
        """Equal training loss across workers cannot establish that each read its own data."""
        from benchmarks.training.cosmos3_nano import _check_distinct

        def duplicate(values, digest):
            values[:] = [digest, digest]

        def distinct(values, digest):
            values[:] = [digest, "different"]

        inputs = dict(video="camera", action="joint")
        with patch("torch.distributed.get_world_size", return_value=2):
            with patch("torch.distributed.all_gather_object", side_effect=duplicate):
                with self.assertRaisesRegex(ValueError, "Repeated"):
                    _check_distinct(inputs)
            with patch("torch.distributed.all_gather_object", side_effect=distinct):
                _check_distinct(inputs)
