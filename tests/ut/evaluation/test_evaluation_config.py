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
"""Recipe discovery and common CLI dispatch preserve policy-specific rollout settings."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import yaml

from hyper_parallel.evaluation.libero import available_models, build_evaluation_policy, read_evaluation_recipe
from hyper_parallel.evaluation.libero import main


class RecipePolicy:
    """Minimal factory verifying runtime interpolation through the shared resolver."""

    def __init__(self, value: str) -> None:
        self.value = value


class TestEvaluationConfiguration(TestCase):
    """Discover recipes and dispatch through a single policy-construction entry."""

    def test_new_recipe_is_discovered_and_built_without_model_dispatch_changes(self) -> None:
        """Adding a recipe makes a new model available through the generic Target builder."""
        with TemporaryDirectory() as directory:
            root = Path(directory)
            recipe_path = root / "extra/recipes/libero_eval.yaml"
            recipe_path.parent.mkdir(parents=True)
            recipe_path.write_text(yaml.safe_dump({"policy": {
                "_target_": f"{__name__}.RecipePolicy", "value": "${runtime.policy_dir}/model.pt",
            }}))
            with patch("hyper_parallel.evaluation.libero._MODEL_ROOT", root):
                self.assertEqual(available_models(), ["extra"])
                recipe = read_evaluation_recipe("extra")
                policy = build_evaluation_policy(recipe, {"policy_dir": "/local/policy"})
                self.assertEqual(policy.value, "/local/policy/model.pt")

    def test_all_model_cli_routes_and_default_rollout_settings(self) -> None:
        """Retain native evaluation budgets and pass policy assets through runtime configuration."""
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in available_models():
                with self.subTest(model=name):
                    output = root / f"{name}.json"
                    args = ["eval_libero", "--model", name, "--policy-dir", str(root), "--output", str(output)]
                    if name == "fastwam":
                        args += ["--wan-dir", str(root)]
                    policy = SimpleNamespace(close=Mock())
                    with patch.object(sys, "argv", args), \
                            patch.dict(sys.modules, {"accelerate.utils": SimpleNamespace(set_seed=Mock())}), \
                            patch("hyper_parallel.evaluation.libero.build_evaluation_policy", return_value=policy), \
                            patch("hyper_parallel.evaluation.libero.evaluate_libero", return_value={}) as evaluate:
                        main()
                    self.assertEqual(evaluate.call_args.kwargs["settle_steps"], 30 if name == "fastwam" else 10)
                    self.assertEqual(evaluate.call_args.kwargs["max_steps"], 400 if name == "fastwam" else None)
                    self.assertEqual(json.loads(output.read_text())["model"], name)
                    policy.close.assert_called_once_with()

    def test_cli_overrides_and_failure_cleanup(self) -> None:
        """Honor explicit rollout budgets and close the policy when evaluation raises."""
        with TemporaryDirectory() as directory:
            root = Path(directory)
            args = ["eval_libero", "--model", "fastwam", "--wan-dir", str(root), "--policy-dir", str(root),
                    "--output", str(root / "result.json"), "--max-steps", "12", "--settle-steps", "4"]
            policy = SimpleNamespace(close=Mock())
            with patch.object(sys, "argv", args), \
                    patch.dict(sys.modules, {"accelerate.utils": SimpleNamespace(set_seed=Mock())}), \
                    patch("hyper_parallel.evaluation.libero.build_evaluation_policy", return_value=policy), \
                    patch("hyper_parallel.evaluation.libero.evaluate_libero",
                          side_effect=RuntimeError("rollout")) as run:
                with self.assertRaisesRegex(RuntimeError, "rollout"):
                    main()
            self.assertEqual(run.call_args.kwargs["settle_steps"], 4)
            self.assertEqual(run.call_args.kwargs["max_steps"], 12)
            policy.close.assert_called_once_with()
            self.assertFalse((root / "result.json").exists())
