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

"""Run the Cosmos Framework Spatial policy service in-process for LIBERO evaluation."""

import base64
from collections import deque
import hashlib
import io
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

from embodied.evaluation.wam_libero import execution_prefix

from .adapters.cosmos_npu import initialize
from .nano_spatial import CONFIG


def spatial_formatter(formatter):
    """Keep the camera layout in cinematography, as in the LIBERO SFT dataset."""
    def format_prompt(data):
        return formatter(dict(data, additional_view_description=(
            "The left half shows the third-person view; the right half shows the wrist-mounted camera."
        )))

    return format_prompt


def _service(pipeline, executor, path, denoise_steps, legacy_prompt):
    from cosmos_framework.scripts.action_policy_server_libero import (
        ActionModelService, ActionPromptJsonFormatter, ActionServerConfig,
    )
    from cosmos_framework.data.generator.action.datasets.libero_lerobot_dataset import LIBEROLeRobotDataset

    class LocalService(ActionModelService):
        """Use the upstream prompt formatter, action normalizer and sampling code without an HTTP server."""

        def __init__(self):
            self.model = SimpleNamespace(input_video_key=pipeline.input_video_key,
                                         generate_samples_from_batch=executor.generate_samples_from_batch)
            self.cfg = ActionServerConfig(
                seed=42, guidance=1.0, num_steps=denoise_steps, fps=20, action_chunk_size=16, max_action_dim=64,
                raw_action_dim=10, dump_dir=None, dump_every=0, http_400_on_error=True,
                action_stats_path=LIBEROLeRobotDataset._stats_path(), action_normalization="quantile_rot",
                experiment_name="action_policy_libero_nano", checkpoint_dir=str(path),
            )
            self.raw_action_dim = self.cfg.raw_action_dim
            self._lock = threading.Lock()
            self.append_duration_fps = self.append_resolution_info = self.format_prompt_as_json = True
            self._prompt_json_formatter = ActionPromptJsonFormatter(caption_key="ai_caption")
            if not legacy_prompt:
                self._prompt_json_formatter = spatial_formatter(self._prompt_json_formatter)
            self.action_min = self.action_range = self.action_mean = self.action_std = None
            self._load_action_normalization_stats()

    return LocalService()


def controller_command(delta, *, binary):
    """Convert the NVIDIA open flag once. Preserve the historical continuous mode for replay."""
    command = np.array(delta, dtype=np.float32, copy=True)
    if command.shape != (7,) or not np.isfinite(command).all():
        raise ValueError("Invalid framewise LIBERO action")
    close = 1 - 2 * float(command[-1])
    command[-1] = np.sign(close) if binary else np.clip(close, -1, 1)
    return command


def replay_frequencies(net, checkpoint, record):
    """Replay an independently verified historical run only for its original DCP manifest."""
    if (checkpoint / "frequencies.json").exists():
        raise ValueError("Cannot override a versioned Nano export")
    source = record.read_bytes()
    data = json.loads(source)
    digest = hashlib.sha256((checkpoint / "model/.metadata").read_bytes()).hexdigest()
    if data.get("dcp_metadata_sha256") != digest:
        raise ValueError("Nano replay record belongs to another checkpoint")
    expected = {"inv_freq", "_timestep_frequencies"}
    buffers = {name: value for name, value in net.named_buffers() if name.rsplit(".", 1)[-1] in expected}
    if len(buffers) != 2 or buffers.keys() != data["buffers"].keys():
        raise ValueError("Incomplete Nano replay record")
    replacements = {}
    for name, original in buffers.items():
        value = torch.tensor(data["buffers"][name], dtype=torch.float32)
        if value.shape != original.shape or not torch.isfinite(value).all():
            raise ValueError(f"Invalid frequency vector {name}")
        replacements[name] = value.to(original.device)
    for name, value in replacements.items():
        module, key = name.rsplit(".", 1)
        net.get_submodule(module).register_buffer(key, value, persistent=False)
    return {"replay_sha256": hashlib.sha256(source).hexdigest()}


class NanoPolicy:
    """Load all endpoint weights, including the action head omitted from base-checkpoint initialization."""

    chunk_size = 16

    def __init__(self, path: Path, *, horizon=16, denoise_steps=10, binary_gripper=True, gripper_vote=False,
                 legacy_prompt=False, replay=None):
        if not 1 <= horizon <= self.chunk_size:
            raise ValueError("Invalid Nano execution horizon")
        self.horizon = horizon
        self.binary_gripper = binary_gripper
        self.gripper_vote = gripper_vote
        self.legacy_prompt = legacy_prompt
        if not (path / "model/.metadata").is_file():
            raise FileNotFoundError("Missing DCP model metadata")
        cfg = initialize(CONFIG, inference=True)
        from benchmarks.training.adapters.cosmos_droid import initialize_and_restore
        from cosmos_framework.utils.lazy_config import instantiate

        pipeline = instantiate(cfg.model)
        executor = instantiate(cfg.executor, pipeline=pipeline)
        executor.on_train_start(torch.contiguous_format)
        self.frequencies = initialize_and_restore(pipeline, path, trained=True)
        if replay is not None:
            self.frequencies = replay_frequencies(pipeline.net, path, replay)
        pipeline.eval()
        self.service = _service(pipeline, executor, path, denoise_steps, legacy_prompt)
        self.queue = deque()

    def reset(self):
        self.queue.clear()

    def close(self):
        self.reset()
        torch.distributed.destroy_process_group()

    def act(self, observation, instruction):
        if not self.queue:
            from cosmos_framework.simulation.libero.closed_loop_eval import (
                _augment_task_prompt_with_viewpoint, _framewise_action_to_delta,
            )
            from lerobot.sim.integrations.libero import canonical_observation

            obs = canonical_observation(observation)
            views = [obs[f"observation.images.{name}"] for name in ("image", "wrist_image")]
            buf = io.BytesIO()
            Image.fromarray(np.concatenate(views, axis=1)).save(buf, format="PNG")
            prompt = (_augment_task_prompt_with_viewpoint(instruction, ["agentview", "wrist"])
                      if self.legacy_prompt else instruction)
            req = dict(image=base64.b64encode(buf.getvalue()).decode("ascii"), prompt=prompt,
                       domain_name="libero", image_size=256)
            raw = np.asarray(self.service.predict_policy_batch([req])["actions"][0], dtype=np.float32)
            if raw.shape != (self.chunk_size, 10) or not np.isfinite(raw).all():
                raise ValueError("Invalid LIBERO Nano action chunk")
            chunk = [controller_command(_framewise_action_to_delta(row, "6d"),
                                        binary=self.binary_gripper and not self.gripper_vote)
                     for row in raw[:self.horizon]]
            self.queue.extend(execution_prefix(chunk, self.horizon, gripper_vote=self.gripper_vote))
        return self.queue.popleft()
