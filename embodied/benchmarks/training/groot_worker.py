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

"""Isolated workers for the GR00T comparison. No policy or batches cross process boundaries."""

import hashlib
import json
import os
import sys
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import torch
import yaml
from accelerate.utils import set_seed

from .capture import fingerprint
from .evidence import digest, training_parameters
from .groot import export_digest, read, write
from .groot_split import partition
from .worker import inventory


def signature(item):
    data = json.dumps(fingerprint(item), sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def parameters(policy):
    """Verify that strict reload restores the actual training endpoint."""
    return {name: digest(p) for name, p in training_parameters(policy).items()}


def schedule(dataset, spec):
    """Each reader builds its own list of raw indices, excluding entire demonstrations."""
    train, held = partition(dataset.meta.episodes, len(dataset))
    order = []
    epoch = 0
    while len(order) < spec["steps"]:
        generator = torch.Generator().manual_seed(spec["seed"] + epoch)
        indices = torch.randperm(len(train), generator=generator)
        order.extend(train[i] for i in indices[:spec["steps"] - len(order)].tolist())
        del indices
        epoch += 1
    return order[:spec["steps"]], held


def train_reference(spec, output):
    """Keep LeRobot's native trainer, reader, processor, optimizer and checkpoint writer."""
    from lerobot.scripts import lerobot_train as native
    from .adapters import lerobot
    from .report import validate_execution

    plan = yaml.safe_load((Path(__file__).parent / "configs/native/groot.yaml").read_text())
    steps = spec["steps"]
    plan["measurement"].update(warmup=0, updates=steps, repeats=1)
    plan["hardware"]["device"] = spec["device"]
    argv = [arg for arg in lerobot.arguments(plan, output) if not arg.startswith("--save_checkpoint=")]
    argv.extend(["--save_checkpoint=true", f"--save_freq={steps}"])
    loaders, cycle, update = native.make_dataloaders, native.cycle, native.update_policy
    windows, held, order = [], [], []
    endpoint = {}

    def make_loaders(*args, **kwargs):
        loader, evaluation = loaders(*args, **kwargs)
        if loader.batch_size != 1 or loader.num_workers or order:
            raise ValueError("Expected one single-sample LeRobot loader")
        indices, validation = schedule(loader.dataset, spec)
        held.extend(validation)
        order.extend(indices)
        loader.batch_sampler.sampler = order
        return loader, evaluation

    def batches(loader):
        for batch in cycle(loader):
            if int(batch["index"]) != order[len(windows)]:
                raise ValueError("Unexpected LeRobot training index")
            windows.append(dict(episode=int(batch["episode_index"]), frame=int(batch["frame_index"])))
            yield batch

    def fixed_update(metrics, policy, batch, optimizer, *args, **kwargs):
        # Match the fixed learning rate used by WorldTrainer's GR00T recipe.
        for group in optimizer.param_groups:
            group["lr"] = group.get("initial_lr", group["lr"])
        result = update(metrics, policy, batch, optimizer, *args, **kwargs)
        if len(windows) == steps:
            endpoint.update(parameters(kwargs["accelerator"].unwrap_model(policy)))
        return result

    with patch.object(lerobot, "arguments", return_value=argv), patch.multiple(
            native, make_dataloaders=make_loaders, cycle=batches, update_policy=fixed_update):
        result = lerobot.run(plan, "lerobot", output)
    validate_execution(plan, "lerobot", result)
    record = result["record"]
    if not record["optimizer"]["changed"] or len(windows) != steps:
        raise ValueError("Missing LeRobot parameter updates or samples")
    rows = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    for row, source, work in zip(rows, windows, record["work"], strict=True):
        row.update(**source, count=work["valid_action_elements"])
    policy = native.get_step_checkpoint_dir(output / "native", steps, steps) / native.PRETRAINED_MODEL_DIR
    return rows, held, policy, endpoint


def train_world(spec, output):
    from embodied.checkpoint import export
    from embodied.config import check_assets, load_config
    from embodied.distributed.backend import init_backend
    from embodied.models.registry import get_model
    from embodied.trainer import WorldTrainer
    from .evidence import WindowProof

    cfg = load_config("groot_n17", ["distributed.backend=torch", f"distributed.device={spec['device']}",
                                    "training.shuffle=false", f"training.steps={spec['steps']}"])
    cfg["output_dir"] = str(output)
    check_assets(cfg)
    write(output / "config.json", cfg)
    with init_backend(cfg["distributed"]) as backend:
        if backend.size != 1:
            raise ValueError("Paired GR00T training requires a single device")
        set_seed(spec["seed"])
        recipe = get_model("groot_n17")(cfg, backend.device)
        indices, held = schedule(recipe.dataset, spec)
        recipe.dataset = torch.utils.data.Subset(recipe.dataset, indices)
        trainer = WorldTrainer(cfg, recipe, backend)
        proof = WindowProof({"measurement": {"warmup": 0, "updates": spec["steps"]}})
        proof.boundary(0, trainer.optimizer)
        trainer.fit()
        rows = []
        for line in (output / "metrics.jsonl").read_text().splitlines():
            row = json.loads(line)
            source, = row["source_windows"]
            count = row["valid_action_elements"]
            proof.work.append(dict(valid_action_elements=count))
            rows.append(dict(step=row["step"], loss=row["loss"], count=count, **source))
        record = {}
        proof.finish(trainer.optimizer, record)
        if not record["optimizer"]["changed"]:
            raise ValueError("No WorldTrainer parameter changed")
        endpoint = parameters(trainer.model)
        export(recipe, backend, trainer.model, output, trainer.step)
    return rows, held, output / "export", endpoint


@torch.no_grad()
def validate(policy, path, device, held, protocol):
    """Score both reloaded policies on one independent protocol with exported processors."""
    from .convergence import check_supervision, controller_target

    root = Path(os.environ["ASSET_ROOT"]) / "data/LIBERO_LeRobot_v3/libero_spatial"
    if hasattr(policy, "processor"):
        from embodied.data.libero import action_windows

        pre = policy.processor
        dataset = action_windows(root, pre.packing["valid_action_horizon"], return_uint8=True)

        def predict(batch):
            return pre.decode(policy.predict_action_chunk(batch)[:, 0])

        def reset():
            # The local predictor has no queue and consumes only one observation.
            pass
    else:
        from lerobot.configs.default import DatasetConfig
        from lerobot.configs.train import TrainPipelineConfig
        from lerobot.datasets.factory import make_dataset
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.processor import policy_output_to_transition, transition_to_policy_action

        dataset = make_dataset(TrainPipelineConfig(
            dataset=DatasetConfig(repo_id="nvidia/LIBERO_LeRobot_v3", root=str(root), video_backend="pyav"),
            policy=policy.config))
        pre, post = make_pre_post_processors(
            policy_cfg=policy.config, pretrained_path=str(path),
            preprocessor_overrides={"device_processor": {"device": "cpu"},
                                    "groot_n1_7_vlm_encode_v1": {"device": "cpu"}})
        if policy.config.action_decode_transform != "libero":
            raise ValueError("Expected LIBERO gripper decoding for controller-space MAE")

        def predict(batch):
            action = policy.select_action(batch)
            return post(transition_to_policy_action(policy_output_to_transition(action)))

        def reset():
            policy.reset()
            pre.reset()
            post.reset()

    if [list(pair) for pair in partition(dataset.meta.episodes, len(dataset))[1]] != held:
        raise ValueError("Validation split changed")
    # Exercise padding explicitly even when all four scored anchors are far from a boundary.
    reserved = {episode for _, episode in held}
    for meta in dataset.meta.episodes:
        if int(meta["episode_index"]) in reserved:
            tail = dataset[int(meta["dataset_to_index"]) - 1]
            reset()
            inputs = pre(torch.utils.data.default_collate([tail]))
            check_supervision(tail, inputs, int(inputs["action_mask"].sum()), dataset.meta.stats["action"])
            if int(tail["episode_index"]) != int(meta["episode_index"]) or not bool(tail["action_is_pad"].any()):
                raise ValueError("No padding at the episode boundary")
    rows = []
    for index, episode in held:
        item = dataset[index]
        if int(item["episode_index"]) != episode or bool(item["action_is_pad"][0]):
            raise ValueError("Wrong or padded validation anchor")
        cameras = [k for k in item if k.startswith("observation.images.")]
        if len(cameras) < 2 or "observation.state" not in item or not item.get("task"):
            raise ValueError("Missing LIBERO cameras, state or task")
        target = controller_target(item["action"][0])
        for draw in range(protocol["draws"]):
            seed = 100000 + index * protocol["draws"] + draw
            reset()
            set_seed(seed)
            inputs = pre(torch.utils.data.default_collate([item]))
            count = int(inputs["action_mask"].sum())
            check_supervision(item, inputs, count, dataset.meta.stats["action"])
            evidence = signature({k: v for k, v in inputs.items() if k != "logging_id"})
            loss, _ = policy({k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()})
            # No action labels, padding flags or loss masks in the prediction path.
            observation = {k: v for k, v in item.items() if k.startswith("observation.") or k == "task"}
            reset()
            set_seed(seed)
            batch = pre(torch.utils.data.default_collate([observation]))
            inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            predicted = predict(inputs)[0].float().cpu()
            if predicted.shape != target.shape or target.shape != (7,):
                raise ValueError("Expected a seven-coordinate LIBERO action")
            rows.append(dict(index=index, episode=episode, draw=draw, seed=seed, inputs=evidence, count=count,
                             target=signature(target), arm_mae=float((predicted[:6] - target[:6]).abs().mean()),
                             gripper_correct=bool(predicted[-1] == target[-1]),
                             action_mae=float((predicted - target).abs().mean()),
                             loss=float(loss)))
    return rows


def simulate(policy, path, device, protocol, seed):
    from embodied.evaluation.libero import evaluate_libero
    if hasattr(policy, "processor"):
        from embodied.evaluation.vla_libero import ActionPolicy

        runner = ActionPolicy(policy)
        horizon = runner.horizon
    else:
        from .adapters.lerobot_libero import LeRobotLiberoPolicy

        runner = LeRobotLiberoPolicy(policy, path, input_device=device)
        horizon = policy.chunk_inference_spec().execution_steps

    class ObservedPolicy:
        """Record the actual instruction, cameras and proprioception before the first action."""

        def reset(self):
            runner.reset()
            self.first = True

        def act(self, observation, instruction):
            if self.first:
                starts.append(signature([instruction, observation]))
                set_seed(seed + (len(starts) - 1) % protocol["episodes"])
                self.first = False
            return runner.act(observation, instruction)

    starts = []
    with closing(runner):
        result = evaluate_libero(ObservedPolicy(), suite="libero_spatial", task_ids=protocol["tasks"],
                                 episodes=protocol["episodes"], seed=seed)
    result["n_action_steps"] = horizon
    records = [row for task in result["per_task"] for row in task["metrics"]["per_episode"]]
    for row, initial in zip(records, starts, strict=True):
        row["initial"] = initial
    return result


def load_export(role, path, horizon):
    """Use each runtime's own exported model and data processors."""
    if role == "lerobot":
        from .adapters.lerobot_libero import reload_reference

        return reload_reference(path, horizon)
    from embodied.evaluation.reload import reload_model

    return reload_model("groot_n17", path, n_action_steps=horizon)


def main():
    phase, role, source, destination = sys.argv[1:]
    root, output = Path(source), Path(destination)
    spec = read(root / "plan.json")
    set_seed(spec["seed"])
    assets = inventory("groot_n17", True)
    if phase == "train":
        diagnostic = read(root / "diagnostic/groot/accuracy/reference/rank-0.json")
        if not assets or assets != diagnostic["inventory"]:
            raise ValueError("Different assets in diagnostic and quality training")
        train = train_reference if role == "lerobot" else train_world
        rows, held, policy, endpoint = train(spec, output)
        result = dict(role=role, rows=rows, held=held, assets=assets, endpoint=endpoint,
                      policy=str(policy.relative_to(root)), digest=export_digest(policy))
    else:
        run = read(root / role / "result.json")
        path = (root / run["policy"]).resolve()
        if not path.is_relative_to((root / role).resolve()) or export_digest(path) != run["digest"]:
            raise ValueError("Export changed after training")
        if assets != run["assets"]:
            raise ValueError("Training assets changed")
        protocol = read(output.parents[1] / "protocol.json")
        device = torch.device(spec["device"] + ":0")
        horizon = protocol["n_action_steps"] if phase == "libero" else None
        policy = load_export(role, path, horizon).to(device)
        if not run["endpoint"] or parameters(policy) != run["endpoint"]:
            raise ValueError("Reloaded parameters differ from the training endpoint")
        if phase == "validation":
            result = validate(policy, path, device, run["held"], protocol)
        elif phase == "libero":
            result = simulate(policy, path, device, protocol, spec["seed"])
        else:
            raise ValueError("Unknown evaluation phase")
    write(output / "result.json", result)


if __name__ == "__main__":
    main()
