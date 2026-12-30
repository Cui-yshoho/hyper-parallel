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

"""Single-device GR00T and π0.5 reference for LeRobot b07adcc5, isolated from WorldTrainer."""

import json
import os
import sys
import time
from contextlib import ExitStack, contextmanager
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import torch

from ..evidence import WindowProof, supervision


def arguments(plan: dict, output: Path) -> list[str]:
    """Build local-only options for raw GR00T or converted LeRobot π0.5 weights."""
    root = Path(os.environ["ASSET_ROOT"]).resolve()
    weights = root / "hf_weights/GR00T-N1.7-3B"
    dataset = root / "data/LIBERO_LeRobot_v3/libero_spatial"
    policy = ["--policy.type=groot", f"--policy.base_model_path={weights}",
              "--policy.embodiment_tag=libero_sim", "--policy.optimizer_fused=false",
              "--policy.use_flash_attention=false"]
    required = [weights / "config.json"]
    if plan["model"] == "pi05":
        weights = Path(os.environ["LEROBOT_PI05_PATH"]).resolve()
        required = [weights / filename for filename in ("config.json", "model.safetensors",
                                                       "policy_preprocessor.json", "policy_postprocessor.json")]
        policy = [f"--policy.path={weights}", "--policy.train_expert_only=true", "--policy.dtype=float32",
                  "--policy.compile_model=false", "--policy.gradient_checkpointing=false",
                  "--policy.optimizer_fused=false",
                  '--rename_map={"observation.images.wrist_image":"observation.images.image2"}']
    for file in (*required, dataset / "meta/info.json"):
        if not file.is_file():
            raise FileNotFoundError(file)
    window = plan["measurement"]
    return ["lerobot-train", *policy,
            "--policy.push_to_hub=false", f"--policy.device={plan['hardware']['device']}",
            "--dataset.repo_id=nvidia/LIBERO_LeRobot_v3", f"--dataset.root={dataset}",
            "--dataset.video_backend=pyav", f"--batch_size={plan['batch']['micro']}",
            f"--steps={window['warmup'] + window['updates']}", f"--seed={plan['seed']}",
            f"--output_dir={output / 'native'}", "--save_checkpoint=false", "--env_eval_freq=0",
            "--log_freq=0", "--num_workers=0"]


def observe(native, argv: list[str], plan: dict, output: Path, trace=None, *, spatial=False) -> dict:
    """Time native fetch through optimizer completion without replacing the training loop."""
    create, cycle, update = native.make_accelerator, native.cycle, native.update_policy
    window = plan["measurement"]
    proof = None if trace else WindowProof(plan)
    counts = []
    rows = []
    result = {}
    api = None
    start = None

    def setup(cfg):
        nonlocal api
        accelerator = create(cfg)
        device = accelerator.device.type
        pi = plan["model"] == "pi05"
        if (accelerator.num_processes != 1 or accelerator.gradient_accumulation_steps != 1
                or device != plan["hardware"]["device"] or cfg.policy.type != ("pi05" if pi else "groot")):
            raise ValueError("LeRobot runtime differs from single-device plan")
        root = Path(os.environ["ASSET_ROOT"]).resolve()
        weights = cfg.policy.pretrained_path if pi else cfg.policy.base_model_path
        expected = Path(os.environ["LEROBOT_PI05_PATH"]) if pi else root / "hf_weights/GR00T-N1.7-3B"
        if (Path(weights).resolve() != expected.resolve()
                or Path(cfg.dataset.root).resolve() != (root / "data/LIBERO_LeRobot_v3/libero_spatial").resolve()):
            raise ValueError("Unexpected LeRobot asset paths")
        api = getattr(torch, device) if device != "cpu" else None
        result["environment"] = dict(device=device, torch=str(torch.__version__))
        result["assets"] = dict(weights=str(weights), data=str(cfg.dataset.root))
        result["effective_config"] = dict(model=plan["model"], backend="lerobot", strategy="single",
                                          devices=1, micro=cfg.batch_size, accumulation=1,
                                          global_batch=cfg.batch_size, steps=cfg.steps, seed=cfg.seed)
        if plan.get("lr_mode", "controlled") == "controlled":
            cfg.scheduler = None
        (output / "native_config.json").write_text(json.dumps(cfg.to_dict(), default=str), encoding="utf-8")
        return accelerator

    def batches(loader):
        nonlocal start
        iterator = cycle(loader)
        while True:
            if len(rows) == window["warmup"]:
                if api:
                    api.synchronize()
                    api.reset_peak_memory_stats()
                start = time.perf_counter()
            batch = next(iterator)
            if trace:
                trace.source(batch)
                trace.seed_preprocessing()
            elif spatial and plan["model"] == "groot_n17":
                from ..native_trace import _seed

                _seed(plan["seed"] + len(rows))
            if start is not None:
                counts.append(len(batch["index"]))
            yield batch

    def step(*args, **kwargs):
        if spatial:
            torch.manual_seed(plan["seed"] + len(rows))
        if proof:
            optimizer = args[3] if len(args) > 3 else kwargs["optimizer"]
            if not rows:
                proof.boundary(0, optimizer)
            if len(rows) >= window["warmup"]:
                inputs = args[2] if len(args) > 2 else kwargs["batch"]
                proof.work.append(supervision(plan["model"], inputs))
        if api is torch.cuda:
            with patch.object(api, "reset_peak_memory_stats", lambda *a, **kw: None):
                response = update(*args, **kwargs)
        else:
            response = update(*args, **kwargs)
        accelerator = kwargs["accelerator"]
        if not accelerator.sync_gradients or accelerator.optimizer_step_was_skipped:
            raise ValueError("Incomplete LeRobot optimizer update")
        if trace:
            trace.finish()
        else:
            proof.boundary(len(rows) + 1, optimizer)
        if len(counts) == window["updates"]:
            if api:
                api.synchronize()
            result["record"] = dict(rank=0, elapsed_s=time.perf_counter() - start, global_samples=counts,
                                    peak_allocated_bytes=api.max_memory_allocated() if api else 0,
                                    peak_reserved_bytes=api.max_memory_reserved() if api else 0)
            if proof:
                proof.finish(optimizer, result["record"])
        rows.append(dict(step=len(rows) + 1, loss=float(response[0].loss.val)))
        return response

    with patch.object(sys, "argv", argv), patch.multiple(native, make_accelerator=setup, cycle=batches,
                                                        update_policy=step):
        native.main()
    if len(rows) != window["warmup"] + window["updates"] or "record" not in result:
        raise ValueError("Incomplete LeRobot window or incompatible training API")
    with (output / "metrics.jsonl").open("x", encoding="utf-8") as stream:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=stream)
    return result


def run(plan: dict, name: str, output: Path, *, diagnostic=False, trajectory=False) -> dict:
    """Run the external framework using its own installed dependencies."""
    argv = arguments(plan, output)
    with native_runtime(plan, spatial_output=output if trajectory and not diagnostic else None) as lerobot_train:
        return _execute(lerobot_train, argv, plan, name, output, diagnostic, trajectory)


@contextmanager
def _pi05_runtime(native, policy_cls, accelerator, spatial=None):
    """Use the same converted weights, host normalization and expert optimizer in both phases."""
    build = native.make_optimizer_and_scheduler

    def fixed_expert(cfg, policy):
        backbone = policy.model.paligemma_with_expert
        paligemma = backbone.paligemma
        # Safetensors stores both names separately. Verify before restoring the shared parameter.
        if not torch.equal(paligemma.lm_head.weight, paligemma.model.language_model.embed_tokens.weight):
            raise ValueError("Converted PaliGemma embedding and LM head differ")
        paligemma.tie_weights(recompute_mapping=False)
        backbone.gemma_expert.lm_head.requires_grad_(False)
        optimizer, scheduler = build(cfg, policy)
        for group in optimizer.param_groups:
            group["foreach"] = False
        return optimizer, scheduler

    # LEROBOT_PI05_PATH is already converted. A second OpenPI remap can drop weights.
    with patch.object(policy_cls, "use_native_pretrained_loader", True), \
            patch.object(native, "make_optimizer_and_scheduler", fixed_expert), \
            _host_batches(accelerator, spatial):
        yield


@contextmanager
def _host_batches(accelerator, spatial):
    """Keep raw observations on the host until policy preprocessing, as in accuracy runs."""
    prepare = accelerator.prepare

    def host_batches(acc, *args, **kwargs):
        if len(args) >= 3 and isinstance(args[1], torch.optim.Optimizer):
            loader = args[2]
            if spatial is not None:
                from ..trajectory import spatial_order

                loader.batch_sampler.sampler = spatial_order(*spatial, loader.dataset)
            elif isinstance(loader, torch.utils.data.DataLoader) and not isinstance(loader.batch_sampler.sampler, list):
                loader.batch_sampler.sampler = torch.utils.data.SequentialSampler(loader.dataset)
            kwargs["device_placement"] = [None, None, False] + [None] * (len(args) - 3)
        return prepare(acc, *args, **kwargs)

    with patch.object(accelerator, "prepare", host_batches):
        yield


@contextmanager
def native_runtime(plan, *, spatial_output=None):
    """Scope the NPU device and local processor overrides to the reference worker."""
    from lerobot.scripts import lerobot_train

    with ExitStack() as stack:
        if plan["hardware"]["device"] == "npu":
            # The external LeRobot config rejects NPU before Accelerate checks the actual device.
            from lerobot.configs import policies

            available = policies.is_torch_device_available

            def available_device(device):
                if device == "npu":
                    return hasattr(torch, "npu") and torch.npu.is_available()
                return available(device)

            stack.enter_context(patch.object(policies, "is_torch_device_available", available_device))
        if plan["model"] == "pi05":
            from accelerate import Accelerator
            from lerobot.policies.pi05.modeling_pi05 import PI05Policy

            spatial = (plan, spatial_output) if spatial_output is not None else None
            stack.enter_context(_pi05_runtime(lerobot_train, PI05Policy, Accelerator, spatial))
        if plan["model"] == "groot_n17":
            from lerobot.policies.groot import processor_groot

            if spatial_output is not None:
                from accelerate import Accelerator

                stack.enter_context(_host_batches(Accelerator, (plan, spatial_output)))

            processor = Path(os.environ["ASSET_ROOT"]) / "hf_weights/Cosmos-Reason2-2B-processor"
            if processor.is_dir():
                stack.enter_context(patch.object(processor_groot, "GROOT_N1_7_BACKBONE_MODEL", str(processor)))
        yield lerobot_train


def _execute(lerobot_train, argv, plan, name, output, diagnostic, trajectory):
    if diagnostic:
        from accelerate import Accelerator
        from ..native_trace import upstream

        with upstream(plan, output, Accelerator, trajectory=trajectory) as trace:
            result = observe(lerobot_train, argv, plan, output, trace)
            result["record"] = trace.record()
    else:
        result = observe(lerobot_train, argv, plan, output, spatial=trajectory)
    result["environment"][name] = version("lerobot")
    (output / "native_argv.json").write_text(json.dumps(argv), encoding="utf-8")
    return result
