"""Use the normal VLM trainer with a local, identical per-rank CSV observer."""

import csv
import dataclasses
import hashlib
import json
import math
import os
import time
from pathlib import Path

import torch
import yaml
from veomni.arguments import parse_args
from veomni.trainer.callbacks import Callback
from veomni.trainer.vlm_trainer import VeOmniVLMArguments, VLMTrainer


class Measurements(Callback):
    def on_train_begin(self, state, **kwargs):
        self.output = Path(os.environ["PERFORMANCE_OUTPUT"])
        self.output.mkdir(parents=True, exist_ok=True)
        self.rank = self.trainer.args.train.global_rank
        self.stream = (self.output / f"metrics_rank{self.rank}.csv").open(
            "w", newline=""
        )
        self.writer = csv.DictWriter(
            self.stream,
            fieldnames=(
                "rank",
                "placements",
                "invocations",
                "step",
                "elapsed_seconds",
                "interval_seconds",
                "loss",
                "grad_norm",
                "lr",
                "allocated_gib",
                "reserved_gib",
                "peak_allocated_gib",
                "peak_reserved_gib",
                "mfu",
                "tokens_per_second",
                "input_lengths",
                "input_sha256",
                "full_input_sha256",
            ),
        )
        self.writer.writeheader()
        self.start = self.previous = time.perf_counter()

    def on_step_begin(self, state, micro_batches=None, **kwargs):
        self.lengths = [batch["input_ids"].shape[-1] for batch in micro_batches]
        digest = hashlib.sha256()
        for batch in micro_batches:
            tokens = batch["input_ids"]
            assert tokens.device.type == "cpu", (
                "Do not add a device synchronization to performance measurements"
            )
            digest.update(tokens.contiguous().numpy().tobytes())
        self.input_hash = digest.hexdigest()
        self.full_input_hash = ""
        if os.environ.get("FULL_PRECISION_INPUT_HASH") == "1":
            full_digest = hashlib.sha256()

            def hash_value(value):
                if isinstance(value, torch.Tensor):
                    assert value.device.type == "cpu", (
                        "Precision input hashing expects CPU batches"
                    )
                    full_digest.update(str((value.dtype, tuple(value.shape))).encode())
                    full_digest.update(
                        value.detach()
                        .contiguous()
                        .reshape(-1)
                        .view(torch.uint8)
                        .numpy()
                        .tobytes()
                    )
                elif isinstance(value, dict):
                    for key in sorted(value):
                        hash_value(key)
                        hash_value(value[key])
                elif isinstance(value, (list, tuple)):
                    full_digest.update(str((type(value).__name__, len(value))).encode())
                    for item in value:
                        hash_value(item)
                else:
                    full_digest.update(
                        json.dumps(value, sort_keys=True, allow_nan=False).encode()
                    )

            hash_value(micro_batches)
            self.full_input_hash = full_digest.hexdigest()

    def on_step_end(self, state, loss, grad_norm, **kwargs):
        now = time.perf_counter()
        loss, grad_norm = float(loss), float(grad_norm)
        if not math.isfinite(loss) or not math.isfinite(grad_norm):
            raise RuntimeError(
                f"Nonfinite training metrics: loss={loss}, grad_norm={grad_norm}"
            )
        metrics = self.trainer.step_env_metrics
        import sys

        counters = sys.modules["track"].counters if "track" in sys.modules else []
        row = dict(
            placements=sum(x["placements"] for x in counters),
            invocations=sum(x["invocations"] for x in counters),
            rank=self.rank,
            step=state.global_step,
            elapsed_seconds=now - self.start,
            interval_seconds=now - self.previous,
            loss=loss,
            grad_norm=grad_norm,
            lr=metrics["training/lr"],
            allocated_gib=torch.npu.memory_allocated() / 2**30,
            reserved_gib=torch.npu.memory_reserved() / 2**30,
            peak_allocated_gib=torch.npu.max_memory_allocated() / 2**30,
            peak_reserved_gib=torch.npu.max_memory_reserved() / 2**30,
            mfu=metrics.get("mfu"),
            tokens_per_second=metrics.get("tokens_per_second(M)", 0) * 1e6,
            input_lengths=json.dumps(self.lengths),
            input_sha256=self.input_hash,
            full_input_sha256=self.full_input_hash,
        )
        self.writer.writerow(row)
        self.stream.flush()
        self.previous = now
        if self.rank == 0:
            print("PERFORMANCE_STEP " + json.dumps(row), flush=True)

    def on_train_end(self, state, **kwargs):
        self.stream.close()


if __name__ == "__main__":
    args = parse_args(VeOmniVLMArguments)
    output = Path(os.environ["PERFORMANCE_OUTPUT"])
    output.mkdir(parents=True, exist_ok=True)
    if int(os.environ.get("RANK", "0")) == 0:
        with (output / "resolved_config.yaml").open("w") as stream:
            yaml.safe_dump(dataclasses.asdict(args), stream, sort_keys=False)
    if args.model.ops_implementation.moe_implementation.endswith("_hot_replica"):
        import track  # noqa: F401
    trainer = VLMTrainer(args)
    from skew_router import restrict_experts

    runtime = trainer.base.model
    restrict_experts(runtime.model.model)
    if "PERFORMANCE_EP_SIZE" in os.environ:
        assert runtime.parallel_state.ep_size == int(os.environ["PERFORMANCE_EP_SIZE"])
    if args.model.accelerator.fsdp_config.fsdp_mode == "hyper_fsdp2":
        import hyper_parallel
        from hyper_parallel import HSDPModule

        assert isinstance(runtime.model, HSDPModule)
        source = os.environ.get("PERFORMANCE_HYPER_SOURCE")
        if source:
            imported_from = Path(hyper_parallel.__file__).resolve()
            assert imported_from.is_relative_to(Path(source).resolve()), imported_from
            if args.train.global_rank == 0:
                print(f"PERFORMANCE_HYPER_SOURCE {imported_from}", flush=True)
    print(
        f"PERFORMANCE_BACKEND rank={args.train.global_rank} ep={runtime.parallel_state.ep_size} "
        f"fsdp={args.model.accelerator.fsdp_config.fsdp_mode} model_type={type(runtime.model).__name__}",
        flush=True,
    )
    implementations = {
        module.veomni_moe.impl
        for module in trainer.base.model.model.modules()
        if hasattr(module, "veomni_moe")
    }
    print(
        f"MEGAMOE_SELECTED rank={args.train.global_rank} implementations={implementations}",
        flush=True,
    )
    assert implementations == {args.model.ops_implementation.moe_implementation}
    trainer.base._callbacks.append(Measurements(trainer.base))
    trainer.train()
