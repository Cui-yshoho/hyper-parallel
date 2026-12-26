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

"""CPU contract tests for paired GR00T evaluation; no model weights or simulator required."""

import copy
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from benchmarks.training import groot
from benchmarks.training.groot_split import partition


def training(role):
    return dict(role=role, digest=role, policy=role + "/export", held=[[j, 2] for j in range(3, 7)], assets={"config": "v1"},
                rows=[dict(step=i, episode=1, frame=f, loss=1 / i, count=7 * (3 - f))
                      for i, f in enumerate([0, 2, 1], 1)])


def validation(index=10):
    return [dict(index=index, episode=2, draw=i, inputs="a", count=7, seed=100000 + index * 2 + i, target="b",
                 action_mae=0.5, arm_mae=0.25, gripper_correct=i == 0, loss=1.0) for i in range(2)]


def rollout(successes):
    records = [dict(episode_ix=i, seed=42 + i, initial=str(i), success=s, steps=4)
               for i, s in enumerate(successes)]
    return dict(n_action_steps=40, settings=dict(suite="libero_spatial", episodes_per_task=2, seed=42, settle_steps=10),
                per_task=[dict(task_id=0, task_group="libero_spatial", max_steps=280,
                               metrics=dict(per_episode=records))])


class TestGrootBaseline(unittest.TestCase):
    def setUp(self):
        self.meta = Mock(total_frames=7, episodes=[
            dict(episode_index=1, dataset_from_index=0, dataset_to_index=3, tasks=["a"]),
            dict(episode_index=2, dataset_from_index=3, dataset_to_index=7, tasks=["a"]),
        ])
        metadata = patch.object(groot, "spatial_metadata", return_value=self.meta)
        metadata.start()
        self.addCleanup(metadata.stop)

    def test_shared_sampling_error(self):
        for field, value in (("frame", 0), ("episode", 7), ("count", 14)):
            runs = [training(role) for role in groot.ROLES]
            for r in runs:
                r["rows"][1][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "step 2"):
                groot.training_summary(runs, 3)
        _, expected = groot.expected_windows(self.meta, 6, 42)
        self.assertEqual(sorted(expected[:3]), sorted(expected[3:]))
        self.assertEqual(expected[:3], [(0, 1, 0, 21), (2, 1, 2, 7), (1, 1, 1, 14)])

    def test_shared_validation_error(self):
        for key, value in (("arm_mae", -1), ("action_mae", -1), ("seed", 100020), ("count", 8)):
            rows = validation()
            rows[1][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                groot.validation_summary([rows, copy.deepcopy(rows)], [[10, 2]], 2)

    def test_protocol_is_independent_of_results(self):
        pair = [rollout([True, False]), rollout([True, False])]
        pair[0]["n_action_steps"] = 16
        with self.assertRaises(ValueError):
            groot.paired_libero(pair, [0], 2, 42)
        pair[1]["n_action_steps"] = 16
        with self.assertRaises(ValueError):
            groot.paired_libero(pair, [0], 2, 42)
        self.assertEqual(groot.paired_libero(pair, [0], 2, 42, 16)["n_action_steps"], 16)
        for mode in ("budget", "initial", "missing"):
            bad = copy.deepcopy(pair)
            for side in bad:
                task = side["per_task"][0]
                rows = task["metrics"]["per_episode"]
                if mode == "budget":
                    task["max_steps"] = 1
                    for row in rows:
                        row["steps"] = 1
                elif mode == "initial":
                    rows[1]["initial"] = rows[0]["initial"]
                else:
                    del side["n_action_steps"]
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                groot.paired_libero(bad, [0], 2, 42, 16)

    def test_portable_reload(self):
        """Load an accelerator export on CPU without relaxing strict state checks."""
        from embodied.evaluation.reload import reload_model

        path = Path("export")
        model, policies, factory = Mock(), Mock(), Mock()
        config = policies.PreTrainedConfig.from_pretrained.return_value
        load = model.GrootPolicy.from_pretrained
        with patch("embodied.evaluation.reload.import_module", side_effect=[model, policies, factory]):
            policy = reload_model("groot_n17", path)
        policies.PreTrainedConfig.from_pretrained.assert_called_once_with(
            path, local_files_only=True, cli_overrides=["--device=cpu"])
        load.assert_called_once_with(path, config=config, local_files_only=True, strict=True)
        self.assertIs(policy, load.return_value.eval.return_value)

    def test_execution_horizon(self):
        from embodied.evaluation.reload import reload_model

        model, policies, factory = Mock(), Mock(), Mock()
        spec = model.GrootPolicy.from_pretrained.return_value.chunk_inference_spec.return_value
        spec.execution_steps = 16
        with patch("embodied.evaluation.reload.import_module", side_effect=[model, policies, factory]):
            reload_model("groot_n17", Path("export"), n_action_steps=16)
        policies.PreTrainedConfig.from_pretrained.assert_called_once_with(
            Path("export"), local_files_only=True, cli_overrides=["--device=cpu", "--n_action_steps=16"])
        with patch("embodied.evaluation.reload.import_module", side_effect=[model, policies]), self.assertRaises(ValueError):
            reload_model("groot_n17", Path("export"), n_action_steps=20)
        with self.assertRaises(ValueError):
            reload_model("groot_n17", Path("export"), n_action_steps=0)
        with self.assertRaises(ValueError):
            reload_model("pi05", Path("export"), n_action_steps=16)

    def test_whole_episodes(self):
        episodes = [dict(episode_index=i, dataset_from_index=5 * i, dataset_to_index=5 * i + 5,
                         tasks=[str(i % 2)]) for i in range(4)]
        train, held = partition(episodes, 20)
        self.assertEqual(train, list(range(10)))
        self.assertEqual({episode for _, episode in held}, {2, 3})
        self.assertEqual(len(held), 8)
        with self.assertRaises(ValueError):
            partition(episodes[:2], 10)

    def test_training(self):
        runs = [training(role) for role in groot.ROLES]
        runs[1]["rows"][0]["loss"] = 2
        self.assertEqual(groot.training_summary(runs, 3)["worldtrainer"]["first_mean"], 2)
        for field, value in (("episode", 2), ("frame", 3), ("count", 6), ("step", 1), ("loss", float("nan"))):
            pair = copy.deepcopy(runs)
            pair[1]["rows"][1][field] = value
            with self.assertRaises(ValueError):
                groot.training_summary(pair, 3)
        for r in runs:
            r["rows"][0]["episode"] = 2
        with self.assertRaises(ValueError):
            groot.training_summary(runs, 3)

    def test_export_changed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "config.json").write_text("{}")
            with self.assertRaises(ValueError):
                groot.export_digest(root)
            (root / "model.safetensors").write_bytes(b"fixture")
            before = groot.export_digest(root)
            (root / "policy_preprocessor.json").write_text("{}")
            self.assertNotEqual(before, groot.export_digest(root))

    def test_validation(self):
        result = groot.validation_summary([validation(), validation()], [[10, 2]], 2)
        self.assertEqual(result["lerobot"]["gripper_accuracy"], 0.5)
        self.assertEqual(result["lerobot"]["first_arm_mae"], 0.25)
        for field, value in (("arm_mae", float("nan")), ("gripper_correct", 1), ("inputs", "other"), ("seed", 17), ("target", "new"),
                             ("draw", 1), ("count", 0), ("loss", float("inf"))):
            pair = [validation(), validation()]
            pair[0][0][field] = value
            with self.assertRaises(ValueError):
                groot.validation_summary(pair, [[10, 2]], 2)
        with self.assertRaises(ValueError):
            groot.validation_summary([validation(), validation()[:1]], [[10, 2]], 2)

    def test_ddp_evidence(self):
        """Require complete, independent updates, unmodified held-out data and equal endpoints."""
        from benchmarks.training.groot_ddp import verify

        import torch

        spans = [dict(episode_index=i, dataset_from_index=10 * i, dataset_to_index=10 * i + 10,
                      tasks=[str(i)]) for i in range(10)]
        spans.extend(dict(episode_index=10 + i, dataset_from_index=100 + 4 * i,
                          dataset_to_index=104 + 4 * i, tasks=[str(i)]) for i in range(10))
        source = patch("benchmarks.training.groot_ddp.spatial_metadata",
                       return_value=Mock(episodes=spans, total_frames=140))
        source.start()
        self.addCleanup(source.stop)
        indices = torch.randperm(100, generator=torch.Generator().manual_seed(42)).tolist()

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for role in groot.ROLES:
                path = root / role
                (path / "export").mkdir(parents=True)
                (path / "export/model.safetensors").write_bytes(b"fixture")
                groot.write(path / "plan.json", dict(steps=1, held=[[100 + i, 10 + i // 4] for i in range(40)],
                                                    initial={"param": "initial"}))
                groot.write(path / "endpoint.json", {"param": "trained"})
                groot.write(path / "done.json", {"steps": 1})
                for rank in range(8):
                    samples = [dict(index=i, episode=i // 10, frame=i % 10, inputs="input",
                                    count=7 * (10 - i % 10), loss=1.,
                                    draws={"noise": ["a"], "time": ["b"]}) for i in indices[rank:16:8]]
                    (path / f"rank{rank}.jsonl").write_text(json.dumps(dict(step=1, grad_norm=1., micro=samples)) + "\n")
            self.assertEqual(verify(root)[1], {"param": "trained"})
            for role in groot.ROLES:
                file = root / role / "rank0.jsonl"
                original = file.read_text()
                row = json.loads(original)
                row["micro"].reverse()
                file.write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "Unexpected DDP window"):
                verify(root)
            for role in groot.ROLES:
                (root / role / "rank0.jsonl").write_text(original)
            last = root / "worldtrainer/rank7.jsonl"
            original = last.read_text()
            for corrupted in ("", original * 2, original.replace("input", "other")):
                last.write_text(corrupted)
                with self.assertRaises(ValueError):
                    verify(root)
            last.write_text(original)
            (root / "worldtrainer/endpoint.json").write_text('{"param": "different"}')
            with self.assertRaises(ValueError):
                verify(root)

    def test_ddp_performance_repeats(self):
        """Count 800 samples per window, use slowest rank time and reject a shared sampling error."""
        from benchmarks.training.groot_ddp_perf import summarize

        windows = [(i, i // 100, i % 100, 7) for i in range(960)]
        held = [[1000 + i, 20 + i // 4] for i in range(40)]
        with tempfile.TemporaryDirectory() as folder, patch.object(groot, "spatial_metadata"), \
                patch.object(groot, "expected_windows", return_value=(held, windows)):
            root = Path(folder)
            for repeat in range(1, 4):
                for role in groot.ROLES:
                    path = root / f"run{repeat}" / role
                    path.mkdir(parents=True)
                    groot.write(path / "plan.json", dict(steps=60, held=held, initial={"w": "base"}))
                    groot.write(path / "done.json", dict(steps=60))
                    for rank in range(8):
                        elapsed = repeat + rank
                        rows = [dict(index=i, episode=e, frame=f, count=n) for i, e, f, n in windows[rank::8]]
                        record = dict(rank=rank, elapsed_s=elapsed, samples=rows, grad_norms=[1.] * 60,
                                      elapsed_by_step_s=[elapsed * j / 50 for j in range(1, 51)],
                                      peak_allocated_bytes=100 - rank, peak_reserved_bytes=120, torch_version="test")
                        groot.write(path / f"rank{rank}.jsonl", record)
            report = summarize(root)
            self.assertEqual(report["accuracy"], "not_run")
            for result in report["results"].values():
                self.assertEqual(result["runs"][0]["samples"], 800)
                self.assertEqual(result["statistics"]["samples_per_s"]["median"], 800 / 9)
                self.assertEqual(result["statistics"]["peak_allocated_bytes"]["maximum"], 100)
            for role in groot.ROLES:
                target = root / "run3" / role / "rank7.jsonl"
                data = groot.read(target)
                data["samples"][-1]["frame"] += 1
                target.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "global position 959"):
                summarize(root)

    def test_ddp_performance_launches(self):
        """Start a fresh process group for each implementation and round, rejecting reused roots."""
        from benchmarks.training.groot_ddp_perf import run_all

        with tempfile.TemporaryDirectory() as folder, patch("subprocess.run") as launch:
            root = Path(folder) / "results"
            run_all(root)
            self.assertEqual([c.args[0][-3] for c in launch.call_args_list],
                             ["lerobot", "worldtrainer", "worldtrainer", "lerobot", "lerobot", "worldtrainer"])
            with self.assertRaises(FileExistsError):
                run_all(root)

    def test_ddp_live_comparison(self):
        """A partial line is retried and a later mismatch stops both jobs."""
        from benchmarks.training.groot_ddp import MatchedWindows

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ref = root / "lerobot"
            ref.mkdir()
            trace = MatchedWindows(root / "worldtrainer", 3, 0, io.StringIO())
            trace.samples = [1, 2]
            trace.micro = 2
            peer = ref / "rank0.jsonl"
            peer.write_text('{"step": 1, "micro": [1, 2], "grad_norm": 0.5}')
            trace.record(0.5)
            self.assertEqual(list(trace.pending), [1])
            with peer.open("a") as stream:
                stream.write('\n{"step": 2, "micro": [3, 4], "grad_norm": 0.6}\n')
            trace.samples.extend([3, 4])
            trace.micro = 4
            with self.assertRaisesRegex(ValueError, "rank 0, step 2"):
                trace.record(0.7)
            other = MatchedWindows(ref, 3, 1, io.StringIO())
            other.samples = [1, 2]
            other.micro = 2
            with self.assertRaisesRegex(ValueError, "rank 0, step 2"):
                other.record(0.5)

    def test_pairing(self):
        runs = [rollout([True, False]), rollout([False, True])]
        runs[1]["per_task"][0]["metrics"]["per_episode"].reverse()
        result = groot.paired_libero(runs, [0], 2, 42)["overall"]
        self.assertEqual(result["delta_pp"], 0)
        self.assertEqual(result["only_lerobot"], 1)
        self.assertEqual(result["only_worldtrainer"], 1)
        for key, value in (("seed", 0), ("initial", "bad"), ("success", 1), ("episode_ix", 0), ("steps", 281)):
            pair = copy.deepcopy(runs)
            pair[1]["per_task"][0]["metrics"]["per_episode"][0][key] = value
            with self.assertRaises(ValueError):
                groot.paired_libero(pair, [0], 2, 42)
        with self.assertRaises(ValueError):
            groot.paired_libero(runs, [0, 1], 2, 42)

    def test_incomplete_backend_replay(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dest = root / "backends/groot/continuity"
            dest.mkdir(parents=True)
            groot.write(dest / "continuity.json", dict(status="matched", reduction_verified=True,
                        backends={"torch": {"replay_verified": True}, "hyper": {"replay_verified": False}}))
            with self.assertRaises(ValueError):
                groot.backend_check(root, {"check_backends": True}, 60, True)

    def test_failed_check_blocks_training(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "run"

            def failed(command, check):
                folder = root / "diagnostic/groot/accuracy"
                folder.mkdir(parents=True)
                groot.write(folder / "accuracy.json", {"status": "mismatch"})

            with patch.object(groot.subprocess, "run", side_effect=failed) as run:
                with patch.object(sys, "argv", ["groot", "--output", str(root)]):
                    with self.assertRaises(ValueError):
                        groot.main()
                self.assertEqual(run.call_count, 1)
                self.assertFalse((root / "comparison.json").exists())

    def test_two_stage_orchestration(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "train"
            out = Path(temp) / "eval"

            def fake_run(command, check):
                self.assertTrue(check)
                if command[2] == "benchmarks.training.suite":
                    diag = root / "diagnostic/groot/accuracy"
                    diag.mkdir(parents=True)
                    groot.write(diag / "accuracy.json", dict(status="sampled_match", scope="independent_pipeline",
                                steps=100, backends=["lerobot", "torch"], model="groot_n17", differences=[],
                                observations=[{"step": i} for i in range(1, 101)]))
                    return
                phase, role, _, dest = command[-4:]
                result = dict(train=training(role), validation=sum((validation(j) for j in range(3, 7)), []),
                              libero=rollout([role == "worldtrainer", False]))[phase]
                groot.write(Path(dest) / "result.json", result)

            with patch.object(groot.subprocess, "run", side_effect=fake_run) as run:
                with patch.object(sys, "argv", ["groot", "--steps", "3", "--output", str(root), "--train-only"]):
                    groot.main()
                self.assertEqual(run.call_count, 3)
                with patch.object(sys, "argv", ["groot", "--training-run", str(root), "--output", str(out),
                                                 "--task-ids", "0", "--episodes", "2"]):
                    groot.main()
                self.assertEqual(run.call_count, 7)
            result = groot.read(out / "comparison.json")
            self.assertEqual(result["libero"]["overall"]["delta_pp"], 50)
            self.assertFalse(result["quality_verified"])


if __name__ == "__main__":
    unittest.main()
