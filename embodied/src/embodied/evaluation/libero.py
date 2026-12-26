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
"""Evaluate robot policies with one LIBERO rollout and reporting protocol."""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from statistics import mean
from time import monotonic
from typing import Any, Protocol

import numpy as np
import torch
import yaml

from accelerate.utils import set_seed

from .reload import reload_model

logger = logging.getLogger(__name__)


class LiberoPolicy(Protocol):
    """A policy acting on a raw LIBERO observation and task instruction."""

    def reset(self) -> None:
        """Clear policy and processor state between episodes."""

    def act(self, observation: dict[str, Any], instruction: str) -> np.ndarray:
        """Return one 7-D LIBERO controller action.

            Args:
                observation: Current simulator observation.
                instruction: Task instruction.
        """

    def close(self) -> None:
        """Release policy runtime resources."""


def rollout(env: Any, policy: LiberoPolicy, *, seed: int, max_steps: int) -> dict[str, Any]:
    """Run one episode until success, simulator termination, or the step limit.

        Args:
            env: Simulator environment.
            policy: Policy implementing reset and act.
            seed: Episode initialization seed.
            max_steps: Maximum controller steps.
    """
    if max_steps < 1:
        raise ValueError("LIBERO max_steps must be positive")
    policy.reset()
    observation, _ = env.reset(seed=seed)
    rewards = []
    success = False
    for _ in range(max_steps):
        action = np.asarray(policy.act(observation, env.task_description), dtype=np.float32)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError(f"LIBERO expects a finite 7-D action, got shape {action.shape}")
        observation, reward, terminated, truncated, info = env.step(action)
        rewards.append(float(reward))
        success = bool(info.get("is_success", False))
        if success or terminated or truncated:
            break
    return {
        "seed": seed, "success": success, "steps": len(rewards),
        "sum_reward": sum(rewards), "max_reward": max(rewards),
    }


def _summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    # The evaluation environment and its metric utilities are optional dependencies.
    from lerobot.utils.eval_stats import success_summary  # pylint: disable=import-outside-toplevel

    return {
        **success_summary([record["success"] for record in records]),
        "avg_sum_reward": mean(record["sum_reward"] for record in records),
        "avg_max_reward": mean(record["max_reward"] for record in records),
        "video_paths": [],
        "predicted_video_paths": [],
    }


def evaluate_libero(
    policy: LiberoPolicy, *, suite: str, task_ids: list[int] | None = None,
    episodes: int = 1, seed: int = 42, max_steps: int | None = None, settle_steps: int = 10,
) -> dict[str, Any]:
    """Run both local and external model policies using the same LIBERO environment settings.

        Args:
            policy: Initialized local or external policy.
            suite: LIBERO suite name.
            task_ids: Optional suite task selection.
            episodes: Episodes per selected task.
            seed: First episode seed.
            max_steps: Optional per-episode step limit.
            settle_steps: Simulator warmup steps.
    """
    if episodes < 1 or settle_steps < 0 or (max_steps is not None and max_steps < 1):
        raise ValueError("LIBERO requires positive episodes and max_steps, and nonnegative settle_steps")
    # LIBERO and its simulator are optional for HyperParallel training.
    from lerobot.sim.integrations.libero import env_fns  # pylint: disable=import-outside-toplevel

    task_factories = env_fns(
        suite, n_envs=1,
        gym_kwargs={
            "task_ids": task_ids, "obs_type": "pixels_agent_pos",
            "observation_height": 256, "observation_width": 256, "num_steps_wait": settle_steps,
        },
        camera_name_mapping={"agentview_image": "image", "robot0_eye_in_hand_image": "wrist_image"},
    )
    started = monotonic()
    per_task = []
    group_records = defaultdict(list)
    with torch.no_grad():
        for group, tasks in task_factories.items():
            for task_id, (factory,) in tasks.items():
                with closing(factory()) as env:
                    # The LIBERO integration exposes its suite-specific budget on this attribute.
                    step_limit = env._max_episode_steps if max_steps is None else max_steps
                    records = [
                        {"episode_ix": episode, **rollout(env, policy, seed=seed + episode, max_steps=step_limit)}
                        for episode in range(episodes)
                    ]
                group_records[group].extend(records)
                summary = _summarize(records)
                logger.info("%s task %d: %d/%d successful episodes", group, task_id,
                            summary["n_success"], summary["n_episodes"])
                per_task.append({
                    "task_group": group, "task_id": task_id, "max_steps": step_limit,
                    "n_episodes": summary["n_episodes"], "n_success": summary["n_success"],
                    "pc_success": summary["pc_success"], "pc_success_ci95": summary["pc_success_ci95"],
                    "metrics": {
                        "sum_rewards": [record["sum_reward"] for record in records],
                        "max_rewards": [record["max_reward"] for record in records],
                        "successes": [record["success"] for record in records],
                        "video_paths": [], "predicted_video_paths": [], "per_episode": records,
                    },
                })
    overall = _summarize([record for records in group_records.values() for record in records])
    elapsed = monotonic() - started
    overall.update(eval_s=elapsed, eval_ep_s=elapsed / overall["n_episodes"])
    return {
        "settings": {"suite": suite, "episodes_per_task": episodes, "seed": seed, "settle_steps": settle_steps},
        "per_task": per_task,
        "per_group": {group: _summarize(records) for group, records in group_records.items()},
        "overall": overall,
    }


def main() -> None:
    """Load an exported policy and run the shared LIBERO evaluator."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["groot_n17", "pi05"], default="groot_n17")
    parser.add_argument("--policy-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task-ids", type=int, nargs="+")
    parser.add_argument("--episodes", type=int, default=1, help="Episodes per task")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-action-steps", type=int, help="GR00T actions to execute before replanning")
    parser.add_argument("--max-steps", type=int, help="Override the suite's per-episode step budget")
    parser.add_argument("--settle-steps", type=int, default=10, help="Override the policy recipe's simulator warmup steps")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    from ..models.groot_n17.libero import LeRobotLiberoPolicy

    logging.basicConfig(level=logging.INFO)
    set_seed(args.seed)
    model = reload_model(args.model, args.policy_dir, n_action_steps=args.n_action_steps).to(args.device)
    with closing(LeRobotLiberoPolicy(model, args.policy_dir, input_device=torch.device(args.device))) as policy:
        result = evaluate_libero(policy, suite=args.suite, task_ids=args.task_ids, episodes=args.episodes,
                                 seed=args.seed, max_steps=args.max_steps, settle_steps=args.settle_steps)
    result.update(model=args.model, policy_dir=str(args.policy_dir.resolve()))
    if args.model == "groot_n17":
        result["n_action_steps"] = model.chunk_inference_spec().execution_steps
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)


if __name__ == "__main__":
    main()
