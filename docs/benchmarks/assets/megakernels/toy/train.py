"""Train a byte-level causal LM on text from packed VLM records with EP=4."""

import gc
import hashlib
import json
import os
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch_npu
from tests.seed_omni.modules.deepseek_v41.test_deepseek_v41_modules import (
    tiny_llm_config,
)
from veomni.distributed.parallel_state import (
    _init_parallel_state,
    clear_parallel_state,
    use_parallel_state,
)
from veomni.models.seed_omni.modules.deepseek_v41.llm.modeling import (
    DeepseekV41Backbone,
)

from track import counters

rank = int(os.environ["LOCAL_RANK"])
mode = os.environ["MODE"]
out = Path(os.environ["PERFORMANCE_OUTPUT"])
steps = int(os.getenv("STEPS", "200"))
H, T, P = 512, 256, 4
torch.npu.set_device(rank)
torch.npu.config.allow_internal_format = False
dist.init_process_group("hccl")
assert dist.get_world_size() == P and mode in ("native", "fused", "hot")
state = _init_parallel_state(
    dp_size=P, dp_shard_size=P, device_type="npu", extra_parallel_sizes=(P,)
)


def data(file, n):
    rows = pq.read_table(
        Path(os.environ["TOY_DATA"]) / file, columns=["conversations"]
    ).to_pylist()
    stream = "\n".join(m["value"] for r in rows for m in r["conversations"]).encode()
    assert len(stream) >= n * P * T + 1
    raw = torch.tensor(list(stream[: n * P * T + 1]), dtype=torch.long)
    return raw.unfold(0, T + 1, T).reshape(n, P, T + 1)[:, rank].contiguous()


def run():
    cfg = tiny_llm_config(
        vocab_size=256,
        hidden_size=H,
        n_routed_experts=16,
        moe_intermediate_size=128,
        num_experts_per_tok=2,
        hc_sinkhorn_iters=20,
        engram_layer_ids=[],
        dsa_indexer_loss=False,
        swiglu_limit=1.0,
    )
    ops = dict(cfg.ops_implementation)
    ops.update(
        mhc_implementation="cann",
        rms_norm_implementation="torch_npu",
        moe_implementation="fused_npu",
        dsa_attention_implementation="eager",
    )
    if mode != "native":
        ops.update(
            moe_implementation="fused_hyper_megamoe_hot_replica"
            if mode == "hot"
            else "fused_hyper_megamoe",
            moe_router_implementation="fused_hyper_megagate",
            mhc_implementation="fused_hyper_megamhc",
        )
    cfg._set_ops_implementation(ops)
    torch.manual_seed(42)
    model = DeepseekV41Backbone(cfg)
    model.byte_embedding = torch.nn.Embedding(256, H)
    model.byte_head = torch.nn.Linear(H, 256, bias=False)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if p.ndim > 1:
                p.normal_(0, 0.02)
            elif "norm" in n or n.endswith(".scale"):
                p.fill_(1.0)
            else:
                p.zero_()
        for layer in model.layers:
            ex = layer.mlp.experts
            for n in ("gate_up_proj", "down_proj"):
                setattr(
                    ex, n, torch.nn.Parameter(getattr(ex, n).chunk(P)[rank].clone())
                )
    train = data("train-00.parquet", steps)
    valid = data("train-01.parquet", 8)
    digest = hashlib.sha256(
        train.numpy().tobytes() + valid.numpy().tobytes()
    ).hexdigest()
    init = hashlib.sha256(
        b"".join(p.detach().numpy().tobytes() for p in model.parameters())
    ).hexdigest()
    train, valid = train.npu(), valid.npu()
    model.to("npu", dtype=torch.bfloat16)
    for layer in model.layers:
        layer.ffn_hc.float()
        layer.attn_hc.float()
        layer.mlp.gate.float()
    params = list(model.named_parameters())
    expert = [(".mlp.experts." in n) for n, p in params]
    assert sum(expert) == 4
    master = [torch.nn.Parameter(p.detach().float().clone()) for n, p in params]
    optim = torch.optim.AdamW(master, lr=0.0003, weight_decay=0.01, foreach=False)
    pos = torch.arange(T, device="npu")[None, :]

    def loss_fn(batch):
        x = model.byte_embedding(batch[None, :-1])
        y = model(x, pos)["hidden_states"]
        return torch.nn.functional.cross_entropy(
            model.byte_head(y).reshape(T, 256).float(), batch[1:]
        )

    @torch.no_grad()
    def validate():
        model.eval()
        val = torch.stack([loss_fn(b) for b in valid]).mean()
        dist.all_reduce(val)
        model.train()
        return val.item() / P

    path = out / f"rank{rank}.jsonl"
    with path.open("w") as f:

        def log(**kw):
            print(json.dumps(kw, allow_nan=False), file=f, flush=True)
            if rank == 0 and kw["step"] % 20 == 0:
                print(kw, flush=True)

        log(step=0, val=validate(), data=digest, init=init)
        for i, b in enumerate(train, 1):
            torch.npu.synchronize()
            dist.barrier()
            start = time.perf_counter()
            model.zero_grad(set_to_none=True)
            loss = loss_fn(b)
            loss.backward()
            dense = []
            shard = []
            for (_, p), m, local in zip(params, master, expert):
                m.grad = None if p.grad is None else p.grad.float()
                if m.grad is not None:
                    (shard if local else dense).append(m.grad)
            flat = torch.cat([g.flatten() for g in dense])
            dist.all_reduce(flat)
            flat.div_(P)
            for g, v in zip(dense, flat.split([g.numel() for g in dense])):
                g.copy_(v.view_as(g))
            for g in shard:
                g.div_(P)
            norm_sq = sum(g.square().sum() for g in shard)
            dist.all_reduce(norm_sq)
            norm = (norm_sq + flat.square().sum()).sqrt()
            optim.step()
            with torch.no_grad():
                for (_, p), m in zip(params, master):
                    p.copy_(m)
            torch.npu.synchronize()
            dt = time.perf_counter() - start
            if dt > 0.3:
                print("SLOW", rank, mode, i, start, dt, flush=True)
            mean = loss.detach().clone()
            dist.all_reduce(mean)
            val = validate() if i % 20 == 0 or i == steps else None
            log(
                step=i,
                loss=mean.item() / P,
                norm=norm.item(),
                seconds=dt,
                val=val,
                placements=sum(c["placements"] for c in counters),
                calls=sum(c["invocations"] for c in counters),
            )


with use_parallel_state(state):
    if os.getenv("PAIRED") == "1":
        base = out
        order = ["fused", "hot", "hot", "fused"]
        if os.getenv("REVERSE") == "1":
            order = ["hot", "fused", "fused", "hot"]

            def trace_gc(phase, info):
                if info["generation"] == 2:
                    print("GC", rank, phase, time.perf_counter(), flush=True)

            gc.callbacks.append(trace_gc)
        for index, mode in enumerate(order):
            out = base / f"{index}_{mode}"
            out.mkdir(exist_ok=True)
            run()
            dist.barrier()
    else:
        run()
clear_parallel_state()
dist.destroy_process_group()
