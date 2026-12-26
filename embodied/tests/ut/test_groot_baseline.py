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
    return dict(role=role, digest=role, policy=role + "/export", held=[[10, 2]], assets={"config": "v1"},
                rows=[dict(step=i, episode=1, frame=i, loss=1 / i, count=7) for i in range(1, 4)])


def validation():
    return [dict(index=10, episode=2, draw=i, inputs="a", count=7, seed=i, target="b",
                 action_mae=0.5, arm_mae=0.25, gripper_correct=i == 0, loss=1.0) for i in range(2)]


def rollout(successes):
    records = [dict(episode_ix=i, seed=42 + i, initial=str(i), success=s, steps=4)
               for i, s in enumerate(successes)]
    return dict(settings=dict(suite="libero_spatial", episodes_per_task=2, seed=42, settle_steps=10),
                per_task=[dict(task_id=0, task_group="libero_spatial", max_steps=10,
                               metrics=dict(per_episode=records))])


class TestGrootBaseline(unittest.TestCase):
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
                    samples = [dict(index=rank + j * 8, episode=0, inputs="input", count=7, loss=1.,
                                    draws={"noise": ["a"], "time": ["b"]}) for j in range(2)]
                    (path / f"rank{rank}.jsonl").write_text(json.dumps(dict(step=1, grad_norm=1., micro=samples)) + "\n")
            self.assertEqual(verify(root)[1], {"param": "trained"})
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
        for key, value in (("seed", 0), ("initial", "bad"), ("success", 1), ("episode_ix", 0), ("steps", 11)):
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
                result = dict(train=training(role), validation=validation(),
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
