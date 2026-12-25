"""EP4 clamped expert parity and skewed-load HotReplica tests."""

import json
import os
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu
from veomni.distributed.parallel_state import (
    _init_parallel_state,
    clear_parallel_state,
    use_parallel_state,
)
from veomni.ops import VeomniOp

from track import counters

root = Path(os.environ["PERFORMANCE_OUTPUT"])
rank = int(os.environ["LOCAL_RANK"])
torch.npu.set_device(rank)
torch.npu.config.allow_internal_format = False
dist.init_process_group("hccl")
P = dist.get_world_size()
state = _init_parallel_state(
    dp_size=P, dp_shard_size=P, device_type="npu", extra_parallel_sizes=(P,)
)


def experiment(name, H, I, E, K, T, lim, skew):
    torch.manual_seed(100 + rank)
    torch.npu.manual_seed_all(100 + rank)

    def rand(*shape, scale=1.0):
        return (
            torch.randn(*shape, device="npu", dtype=torch.bfloat16)
            .mul_(scale)
            .requires_grad_()
        )

    x = rand(T, H)
    w = rand(E // P, 2 * I, H, scale=0.05 if lim else 0.02)
    d = rand(E // P, H, I, scale=0.02)
    probs = torch.rand(T, K, device="npu").softmax(-1).bfloat16().requires_grad_()
    ids = torch.rand(T, E, device="npu").topk(K, dim=-1).indices
    if skew:
        ids = torch.rand(T, E // P, device="npu").topk(K, dim=-1).indices
    empty = x.new_empty(0)
    upstream = torch.randn_like(x)
    base = VeomniOp(
        "moe_experts", "standard", "fused_hyper_megamoe" if skew else "fused_npu"
    )
    alt = VeomniOp(
        "moe_experts",
        "standard",
        "fused_hyper_megamoe_hot_replica" if skew else "fused_hyper_megamoe",
    )

    def step(op):
        out = op(x, probs, ids, empty, empty, d, w, num_experts=E, swiglu_limit=lim)
        return (out.detach(), *torch.autograd.grad(out, (x, probs, w, d), upstream))

    a = step(base)
    b = step(alt)
    errors = {}
    for label, u, v in zip(["out", "input", "routing", "gate_up", "down"], a, b):
        # Chunk the two large expert gradients to keep the comparison below the HBM limit.
        parts = [
            torch.stack(
                [(l.float() - r.float()).square().sum(), l.float().square().sum()]
            )
            for l, r in zip(
                u.split(4 if u.ndim == 3 else 2048), v.split(4 if v.ndim == 3 else 2048)
            )
        ]
        stats = torch.stack(parts).sum(0)
        dist.all_reduce(stats)
        errors[label] = (stats[0] / stats[1].clamp_min(1e-20)).sqrt().item()
    del a, b
    print("PARITY", rank, name, errors, counters, flush=True)
    for _ in range(4):
        step(base)
        step(alt)
    samples = {"base": [], "fused": []}
    for i in range(6):
        for key, op in [("base", base), ("fused", alt)][:: (-1) ** i]:
            torch.npu.synchronize()
            dist.barrier()
            torch.npu.synchronize()
            t = time.perf_counter()
            for _ in range(5):
                step(op)
            torch.npu.synchronize()
            elapsed = torch.tensor([(time.perf_counter() - t) * 200], device="npu")
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            samples[key].append(elapsed.item())
    report = dict(
        geometry=[H, I, E, K, T],
        limit=lim,
        grad_and_output_errors=errors,
        times_ms=samples,
        median_ms={k: statistics.median(v) for k, v in samples.items()},
        counters=counters if skew else [],
    )
    if rank == 0:
        print("RESULT", name, report, flush=True)
        (root / (name + ".json")).write_text(
            json.dumps(report, allow_nan=False, indent=2)
        )


try:
    with use_parallel_state(state):
        experiment("skew", 2048, 512, 256, 8, 8192, None, True)
        torch.npu.empty_cache()
        experiment("clamp", 5120, 2304, 384, 6, 8192, 10.0, False)
finally:
    clear_parallel_state()
    dist.destroy_process_group()
