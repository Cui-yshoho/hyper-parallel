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

"""Exercise ordered loading, replay, failure propagation and copy-stream dependencies."""

import json
import random
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from embodied.config import load_config
from embodied.data.loader import Windows
from embodied.data.transfer import CopyAhead
from embodied.models.conditioning import online_encoders, place_encoders
from embodied.models.fastwam.prompt import PromptEncoder
from embodied.train import run


class BulkDataset:
    """Require the bulk read path and expose all three worker RNGs."""

    def __len__(self):
        return 17

    def __getitems__(self, indices):
        return [{"frame_index": i, "episode_index": 0,
                 "value": [random.random(), np.random.rand(), torch.rand(()).item()]}
                for i in indices]


class BrokenDataset(BulkDataset):
    def __getitems__(self, indices):
        raise ValueError("bad camera frame")


class TestDataPipeline(unittest.TestCase):
    def test_settings(self):
        cfg = load_config("smoke", [])
        self.assertEqual(cfg["loader"], dict(num_workers=0, prefetch_factor=1, timeout=120, async_h2d=False))
        for opt in ("num_workers=-1", "num_workers=true", "prefetch_factor=0", "timeout=0", "async_h2d=1",
                    "async_h2d=true", "unknown=1"):
            with self.subTest(opt=opt), self.assertRaises(ValueError):
                load_config("smoke", [f"loader.{opt}"])
        for device in ("cuda", "npu"):
            cfg = load_config("smoke", [f"distributed.device={device}", "loader.async_h2d=true"])
            self.assertTrue(cfg["loader"]["async_h2d"])

    def test_training_and_resume(self):
        with tempfile.TemporaryDirectory() as root:
            def train(name, workers, resume=None):
                dest = Path(root) / name
                cfg = load_config("smoke", [f"output_dir={dest}", "training.shuffle=true",
                                           "training.micro_batch=10", f"loader.num_workers={workers}",
                                           "loader.prefetch_factor=2"])
                run(cfg, resume)
                rows = [json.loads(line) for line in (dest / "metrics.jsonl").read_text().splitlines()]
                return [[r[k] for k in ("window_ids", "valid_action_elements", "loss", "grad_norm")] for r in rows]

            base = train("sync", 0)
            self.assertEqual(train("parallel", 2), base)
            self.assertEqual(train("resume", 1, Path(root) / "parallel/step-2"), base[2:])
            with self.assertRaisesRegex(ValueError, "same assets"):
                train("switched", 0, Path(root) / "parallel/step-2")
            states = [torch.load(Path(root) / name / "export/policy.pt", weights_only=True)
                      for name in ("sync", "parallel", "resume")]
            for state in states[1:]:
                torch.testing.assert_close(state, states[0], rtol=0, atol=0)

    def test_resume_bulk_rank_and_worker_error(self):
        settings = dict(steps=3, seed=11, accumulation=2, micro_batch=2, shuffle=False)
        rank = SimpleNamespace(rank=1, size=2)

        def reader(dataset, workers):
            # The lambda must stay in the parent, even with spawn.
            recipe = SimpleNamespace(dataset=dataset, batch=lambda rows: (torch.tensor([s["value"] for s in rows]), 2))
            windows = Windows(recipe, settings, rank, dict(num_workers=workers, prefetch_factor=2))
            self.addCleanup(windows.close)
            return windows

        stream = reader(BulkDataset(), 2)
        before = torch.get_rng_state()
        self.assertEqual(stream.fetch(0)[1], [2, 3, 6, 7])
        batches, ids = stream.fetch(1)
        self.assertEqual(ids, [10, 11, 14, 15])
        self.assertEqual([s["frame"] for s in stream.sources], ids)
        stream.close()
        python_rng, numpy_rng = random.getstate(), np.random.get_state()
        torch.testing.assert_close(reader(BulkDataset(), 0).fetch(1), (batches, ids), rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "bad camera frame"):
            reader(BrokenDataset(), 0).fetch(0)
        self.assertEqual(random.getstate(), python_rng)
        np.testing.assert_equal(np.random.get_state(), numpy_rng)
        resumed = reader(BulkDataset(), 1)
        torch.testing.assert_close(resumed.fetch(1), (batches, ids), rtol=0, atol=0)
        self.assertEqual(resumed.fetch(2)[1], [1, 2, 5, 6])
        resumed.close()
        self.assertTrue(torch.equal(torch.get_rng_state(), before))
        with self.assertRaisesRegex(ValueError, "bad camera frame"):
            reader(BrokenDataset(), 1).fetch(0)

    def test_encoder_residency(self):
        device = torch.device("cpu")
        for keep in ([], ["text_encoder"], ["vae"], ["text_encoder", "vae"]):
            cfg = load_config("openwam_alpha", [f"resident_encoders={keep}"])
            modules = {key: Mock() for key in ("text_encoder", "vae")}
            for module in modules.values():
                module.parameters.return_value = []
            moving = place_encoders(modules, cfg["resident_encoders"], device)
            for _ in range(2):
                with online_encoders(moving, device) as times:
                    pass
                self.assertIn("conditioning_host_ms", times)
            for key, module in modules.items():
                self.assertEqual(module.to.call_count, 1 if key in keep else 2)
                self.assertEqual(module.cpu.call_count, 0 if key in keep else 3)
        for option in ("[vae]", "[text_encoder,text_encoder]", "true"):
            with self.assertRaises(ValueError):
                load_config("fastwam", ["resident_encoders=" + option])
        with self.assertRaises(ValueError):
            place_encoders({"vae": torch.nn.Linear(1, 1)}, ["vae"], device)

    def test_fastwam_temporary_weights(self):
        """Only the text module should move, and it must regain its CPU state even on failure."""
        policy = torch.nn.Module()
        policy.expert = torch.nn.Linear(2, 2)
        text = policy.text_encoder = torch.nn.Linear(2, 2).eval().requires_grad_(False)
        text.register_buffer("mask", torch.ones(2, dtype=torch.bool), persistent=False)
        weight, mask = text.weight, text.mask

        def encode(prompts):
            self.assertEqual(prompts, ["left", "right"])
            self.assertFalse(torch.is_grad_enabled())
            self.assertEqual(policy.expert.weight.device.type, "cpu")
            self.assertEqual(text.weight.device.type, "meta")
            self.assertEqual(text.mask.device.type, "meta")
            return text.weight, text.mask

        policy.encode_prompt = Mock(side_effect=encode)
        # A meta tensor has no storage. Copying the temporary state back would fail.
        encoder = PromptEncoder(policy, torch.device("meta"), [])
        for _ in range(2):
            _, _, timings = encoder.encode(["left", "right"])
            self.assertEqual(set(timings), {"text_encoder_to_device_host_ms", "conditioning_host_ms"})
            self.assertIs(text.weight, weight)
            self.assertIs(text.mask, mask)
        self.assertEqual(policy.encode_prompt.call_count, 2)
        policy.encode_prompt.side_effect = RuntimeError("bad prompt")
        with self.assertRaisesRegex(RuntimeError, "bad prompt"):
            encoder.encode(["left"])
        self.assertIs(text.weight, weight)
        self.assertIs(text.mask, mask)

    def test_fastwam_online_prompt(self):
        """Check exact online outputs and padding for both placement policies."""
        policy = torch.nn.Module()
        policy.text_encoder = torch.nn.Linear(2, 4).eval().requires_grad_(False)

        def encode(prompts):
            data = torch.tensor([[len(prompt), 1] for prompt in prompts], dtype=torch.float32)
            return policy.text_encoder(data), data.bool()

        policy.encode_prompt = encode
        for resident in ([], ["text_encoder"]):
            encoder = PromptEncoder(policy, torch.device("cpu"), resident)
            for prompts in (["a", "bc"], ["", "robot"]):
                with patch.object(policy, "encode_prompt", wraps=encode) as record:
                    context, mask, timings = encoder.encode(prompts)
                    record.assert_called_once_with(prompts)
                torch.testing.assert_close((context, mask), encode(prompts), rtol=0, atol=0)
                self.assertEqual("text_encoder_to_device_host_ms" in timings, not resident)
                self.assertNotIn("text_encoder_to_cpu_host_ms", timings)
        policy.text_encoder.requires_grad_(True)
        with self.assertRaisesRegex(ValueError, "frozen"):
            PromptEncoder(policy, torch.device("cpu"), [])

    def test_encoder_timings(self):
        """Measure host work per microbatch, reset on update and offload after errors."""
        module = Mock()
        device = torch.device("cpu")
        with patch("embodied.models.conditioning.time.perf_counter", side_effect=[0, 1, 1, 3, 3, 6]):
            with online_encoders({"vae": module}, device) as timings:
                module.to.assert_called_once_with(device)
        module.cpu.assert_called_once()
        self.assertEqual(timings, dict(vae_to_device_host_ms=1000, conditioning_host_ms=2000,
                                       vae_to_cpu_host_ms=3000))
        with self.assertRaisesRegex(RuntimeError, "bad input"):
            with online_encoders({"vae": module}, device):
                raise RuntimeError("bad input")
        self.assertEqual(module.cpu.call_count, 2)
        settings = dict(seed=42, accumulation=2, micro_batch=1, shuffle=False)
        recipe = SimpleNamespace(dataset=range(4), batch=lambda rows: (rows, 1), encoder_timings=timings)
        windows = Windows(recipe, settings, SimpleNamespace(rank=0, size=1))
        for step in (0, 1):
            windows.fetch(step)
            self.assertEqual(windows.encoder_timings, {key: 2 * value for key, value in timings.items()})

    def test_worker_tensor_to_accelerator(self):
        """Exercise real tensor IPC, pinning and accelerator consumption when available."""
        kind = next((k for k in ("npu", "cuda") if hasattr(torch, k) and getattr(torch, k).is_available()), None)
        if kind is None:
            self.skipTest("Requires CUDA or NPU")
        api = getattr(torch, kind)
        device = torch.device(kind, api.current_device())
        backend = SimpleNamespace(api=api, device=device, rank=0, size=1)
        dataset = torch.utils.data.TensorDataset(torch.arange(12).reshape(4, 3))
        recipe = SimpleNamespace(dataset=dataset, batch=lambda rows: (torch.stack([x[0] for x in rows]), len(rows)))
        windows = Windows(recipe, dict(steps=1, seed=1, accumulation=2, micro_batch=2, shuffle=False),
                          backend, dict(num_workers=1, prefetch_factor=1))
        self.addCleanup(windows.close)
        batches, _ = windows.fetch(0)
        transfer = CopyAhead(backend)
        result = [x + 1 for x, _ in transfer.batches(batches)]
        self.assertEqual(result[0].device, device)
        self.assertEqual(transfer.nbytes, 12 * 8)
        torch.testing.assert_close(torch.cat(result).cpu(), torch.arange(12).reshape(4, 3) + 1)

    def test_copy_ahead(self):
        api = Mock()
        api.stream.side_effect = lambda stream: nullcontext()
        device = torch.device("cuda:0")
        events = [Mock() for _ in range(3)]
        api.Event.side_effect = events
        transfer = CopyAhead(SimpleNamespace(api=api, device=device))
        host = Mock(spec=torch.Tensor)
        host.device = torch.device("cpu")
        host.is_pinned.return_value = False
        host.numel.return_value = 8
        host.element_size.return_value = 4
        already = Mock(spec=torch.Tensor)
        already.device = device
        batch = ({"nested": [(host, already)], "task": "pick"}, 7)
        stream = transfer.batches([batch] * 3)
        self.assertEqual(transfer.nbytes, 32)
        inputs, count = next(stream)
        self.assertEqual((inputs["task"], count), ("pick", 7))
        self.assertIs(inputs["nested"][0][1], already)
        already.to.assert_not_called()
        self.assertEqual(host.pin_memory.call_count, 2)
        host.pin_memory.return_value.to.assert_called_with(device, non_blocking=True)
        current = api.current_stream.return_value
        current.wait_event.assert_called_once_with(events[0])
        inputs["nested"][0][0].record_stream.assert_called_once_with(current)
        events[1].record.assert_called_once_with(transfer.stream)
        events[2].record.assert_not_called()
        self.assertEqual(len(list(stream)), 2)
        self.assertEqual(current.wait_event.call_count, 3)
        current.wait_event.assert_called_with(events[-1])
        self.assertEqual(transfer.nbytes, 96)
