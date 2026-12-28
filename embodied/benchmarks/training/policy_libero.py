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

"""Record complete LIBERO Spatial tasks with per-episode initial observation hashes."""

import argparse
import json
from contextlib import closing
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np
import torch
from accelerate.utils import set_seed

from embodied.evaluation.libero import rollout
from embodied.evaluation.reload import reload_model

from .groot_worker import signature
from .policy_convergence import MODELS, _write
from .policy_report import HORIZONS

CHUNK_SIZE = {"groot_n17": 40, "fastwam": 32, "cosmos3_nano": 16, "cosmos3_edge": 32, "openwam_alpha": 32}


def execution_steps(model, requested):
    """Keep the original prediction length when evaluating shorter closed-loop prefixes."""
    if requested is None:
        return HORIZONS[model]
    if model not in CHUNK_SIZE or not 1 <= requested <= CHUNK_SIZE[model]:
        raise ValueError(f"Invalid execution horizon for {model}: {requested}")
    return requested


class ObservedPolicy:
    """Reseed diffusion at the first observation, independently for each evaluation episode."""

    def __init__(self, policy, trace=False):
        self.policy = policy
        self.initial = None
        self.seed = None
        self.trace = [] if trace else None

    def reset(self):
        self.policy.reset()
        self.initial = None
        if self.trace is not None:
            self.trace.clear()

    def act(self, observation, instruction):
        if self.initial is None:
            self.initial = signature([instruction, observation])
            set_seed(self.seed)
        action = self.policy.act(observation, instruction)
        if self.trace is not None:
            robot = observation["robot_state"]
            fingers = robot["gripper"]["qpos"]
            self.trace.append(dict(xyz=np.asarray(robot["eef"]["pos"]).tolist(),
                                   gap=float(fingers[0] - fingers[1]), action=np.asarray(action).tolist()))
        return action


class ChunkEnvironment:
    """Skip RGB rendering only for queued actions whose next observation goes unused."""

    def __init__(self, env, policy):
        self.env = env
        self.policy = policy
        self.task_description = env.task_description

    def reset(self, *, seed):
        return self.env.reset(seed=seed)

    @staticmethod
    def _unused_rgb(*, width, height, depth=False, **kwargs):
        if depth or kwargs.get("segmentation"):
            raise ValueError("Only RGB observations can be skipped")
        return np.zeros((height, width, 3), dtype=np.uint8)

    def step(self, action):
        if hasattr(self.policy, "queue"):
            queued = self.policy.queue
        else:
            net = self.policy.policy
            if (getattr(net.config, "use_visual_memory", False)
                    or getattr(net.config, "use_proprioceptive_memory", False)):
                return self.env.step(action)
            queued = net._action_queue
        if not queued:
            return self.env.step(action)
        with patch.object(self.env._env.env.sim, "render", self._unused_rgb):
            return self.env.step(action)


def load_policy(name, path, device, horizon=None, denoise_steps=None, *, nano_gripper=None, gripper_vote=False,
                nano_legacy_prompt=False, nano_replay=None):
    """Strictly reload a standalone policy export."""
    steps = execution_steps(name, horizon)
    if nano_replay is not None and name != "cosmos3_nano":
        raise ValueError("Frequency replay requires Cosmos3-Nano")
    if nano_legacy_prompt and name != "cosmos3_nano":
        raise ValueError("The legacy Nano prompt requires Cosmos3-Nano")
    if gripper_vote and (name not in ("cosmos3_edge", "cosmos3_nano", "openwam_alpha") or nano_gripper):
        raise ValueError("Gripper voting requires an OpenWAM or Cosmos policy without a gripper override")
    if nano_gripper is not None and (name != "cosmos3_nano" or nano_gripper not in ("binary", "continuous")):
        raise ValueError("The Nano gripper option requires Cosmos3-Nano")
    if denoise_steps is not None and (denoise_steps < 1 or name in ("pi05", "groot_n17")):
        raise ValueError("The denoising override requires a WAM and a positive step count")
    if name == "cosmos3_nano":
        from .nano_libero import NanoPolicy

        return NanoPolicy(path, horizon=steps, denoise_steps=denoise_steps or 10,
                          binary_gripper=nano_gripper != "continuous", gripper_vote=gripper_vote,
                          legacy_prompt=nano_legacy_prompt, replay=nano_replay)
    if name in ("pi05", "groot_n17"):
        from embodied.models.groot_n17.libero import LeRobotLiberoPolicy

        model = reload_model(name, path, n_action_steps=steps if name == "groot_n17" else None).to(device)
        return LeRobotLiberoPolicy(model, path, input_device=device)
    from embodied.evaluation.wam_libero import WamPolicy

    policy = WamPolicy(name, path, device, steps=denoise_steps or 10, gripper_vote=gripper_vote)
    policy.horizon = steps
    return policy


@torch.no_grad()
def run_tasks(policy, spec, tasks, output, trace=False):
    """Use one environment per task so that LIBERO advances through the ordered initial states."""
    from lerobot.sim.integrations.libero import env_fns

    factories = env_fns(
        "libero_spatial", n_envs=1,
        gym_kwargs=dict(task_ids=tasks, obs_type="pixels_agent_pos", observation_height=256, observation_width=256,
                        num_steps_wait=10),
        camera_name_mapping={"agentview_image": "image", "robot0_eye_in_hand_image": "wrist_image"},
    )
    wrapper = ObservedPolicy(policy, trace)
    for group in factories.values():
        for task, (factory,) in group.items():
            path = output / f"task-{task}.json"
            if path.exists():
                raise FileExistsError(path)
            records = []
            with closing(factory()) as base:
                env = ChunkEnvironment(base, policy) if spec["skip_unused_rgb"] else base
                for episode in range(spec["episodes"]):
                    wrapper.seed = 42 + episode
                    start = monotonic()
                    result = rollout(env, wrapper, seed=wrapper.seed, max_steps=280)
                    record = dict(task=task, episode=episode, initial=wrapper.initial,
                                  seconds=monotonic() - start, **result)
                    if trace:
                        _write(output / f"trace-{task}-{episode}.json", wrapper.trace)
                    records.append(record)
                    if len({row["initial"] for row in records}) != len(records):
                        raise ValueError("Repeated initial observation within a task")
                    _write(path, dict(spec=spec, records=records))
                    print(json.dumps(record), flush=True)


def main():
    """Distribute distinct tasks to independent workers sharing a new output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=(*MODELS, "cosmos3_nano", "groot_n17"))
    parser.add_argument("--policy-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task-ids", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--skip-unused-rgb", action="store_true")
    parser.add_argument("--horizon", type=int, help="Execute this prefix of each prediction before replanning")
    parser.add_argument("--denoise-steps", type=int, help="Override the WAM diffusion sampling step count")
    parser.add_argument("--nano-gripper", choices=["binary", "continuous"],
                        help="Use binary commands (default) or replay the original continuous Nano controller")
    parser.add_argument("--nano-replay", type=Path,
                        help="Recover a legacy Nano policy with its verified training frequency record")
    parser.add_argument("--nano-legacy-prompt", action="store_true",
                        help="Replay the historical Nano caption with camera metadata appended to the task")
    parser.add_argument("--gripper-vote", action="store_true", help="Apply the sign of the mean prefix command")
    parser.add_argument("--trace", action="store_true", help="Log measured EEF position, finger gap and command")
    parser.add_argument("--device", default="npu:0")
    args = parser.parse_args()
    if (not 1 <= args.episodes <= 10 or len(set(args.task_ids)) != len(args.task_ids)
            or any(t not in range(10) for t in args.task_ids)):
        parser.error("Expected distinct Spatial tasks 0–9 and one to ten episodes per task")
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.policy_dir.resolve(strict=True)
    set_seed(42)
    with closing(load_policy(args.model, path, torch.device(args.device), args.horizon, args.denoise_steps,
                             nano_gripper=args.nano_gripper, gripper_vote=args.gripper_vote,
                             nano_legacy_prompt=args.nano_legacy_prompt, nano_replay=args.nano_replay)) as policy:
        horizon = policy.horizon if hasattr(policy, "horizon") else policy.policy.config.n_action_steps
        spec = dict(model=args.model, export=str(path), episodes=args.episodes, seed=42,
                    suite="libero_spatial", settle_steps=10, max_steps=280, horizon=horizon,
                    skip_unused_rgb=args.skip_unused_rgb)
        if args.model == "pi05":
            spec["gripper"] = "binary_open_to_libero"
        if args.model == "cosmos3_nano":
            spec["gripper"] = "binary_open_to_libero" if policy.binary_gripper else "continuous_open_to_libero"
            spec["prompt"] = "legacy" if policy.legacy_prompt else "sft_layout"
            spec["frequencies"] = policy.frequencies
        if args.gripper_vote:
            spec["gripper"] = "prefix_mean_sign"
        if args.denoise_steps is not None:
            spec["denoise_steps"] = args.denoise_steps
        run_tasks(policy, spec, args.task_ids, args.output, args.trace)


if __name__ == "__main__":
    main()
