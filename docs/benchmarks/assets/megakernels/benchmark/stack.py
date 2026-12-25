"""Two-layer V4.1 decoder smoke with model-owned parameters and EP shards."""

import json
import os
from pathlib import Path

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

from veomni.ops import VeomniOp

variant = os.getenv("MHC_REFERENCE", "eager")
assert variant in ("eager", "post", "norm", "cann")
prefix = "" if variant == "eager" else variant + "_"
rank = int(os.environ["LOCAL_RANK"])
torch.npu.set_device(rank)
torch.npu.config.allow_internal_format = False
dist.init_process_group("hccl")
P = dist.get_world_size()
state = _init_parallel_state(
    dp_size=P, dp_shard_size=P, device_type="npu", extra_parallel_sizes=(P,)
)
H, T = 512, 256


def build(fused):
    cfg = tiny_llm_config(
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
    ops.update(moe_implementation="fused_npu", dsa_attention_implementation="eager")
    if variant in ("post", "cann"):
        ops.update(mhc_implementation="cann")
    if variant in ("norm", "cann"):
        ops.update(rms_norm_implementation="torch_npu")
    if fused in ("moe", "all", "no_mhc"):
        ops.update(moe_implementation="fused_hyper_megamoe_hot_replica")
    if fused in ("gate", "all", "no_mhc"):
        ops.update(moe_router_implementation="fused_hyper_megagate")
    use_boundary = fused in ("mhc", "all", "fixed_mhc")
    if use_boundary and variant in ("post", "cann"):
        ops.update(mhc_implementation="fused_hyper_megamhc")
    cfg._set_ops_implementation(ops)
    torch.manual_seed(42)
    model = DeepseekV41Backbone(cfg)
    if use_boundary and variant in ("eager", "norm"):
        # Diagnostic only: reproduce the original eager residual comparison.
        for layer in model.layers:
            layer.veomni_boundary = VeomniOp("mhc", "shifted", "fused_hyper_megamhc")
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
    model.to("npu", dtype=torch.bfloat16)
    for layer in model.layers:
        layer.ffn_hc.float()
        layer.attn_hc.float()
        layer.mlp.gate.float()
    return model


with use_parallel_state(state):
    a = build(False)
    torch.manual_seed(rank + 50)
    x = torch.randn(1, T, H).to("npu", dtype=torch.bfloat16).requires_grad_()
    pos = torch.arange(T, device="npu")[None, :]
    mask = pos % 5 == 0
    target = torch.randn_like(x)

    def run(model):
        x.grad = None
        y = model(x, pos, image_mask=mask)["hidden_states"]
        loss = (y.float() * target).mean()
        loss.backward()
        grads = {
            n: p.grad.float().cpu()
            for n, p in model.named_parameters()
            if p.grad is not None
        }
        assert all(g.isfinite().all() for g in grads.values())
        return y.float().detach().cpu(), x.grad.float().cpu(), grads

    def rel(a, b):
        return ((a - b).norm() / a.norm().clamp_min(1e-12)).item()

    reports = {}

    def capture(model):
        routes = []
        for layer in model.layers:
            layer.mlp.gate.register_forward_hook(
                lambda mod, inputs, out: routes.append(
                    out[2].detach().cpu().sort(-1).values
                )
            )
        return routes

    routes = capture(a)
    y, u, g = run(a)
    for mode in ["gate", "moe", "no_mhc", "mhc", "fixed_mhc", "all"]:
        if variant in ("post", "norm") and mode not in ("mhc", "all"):
            continue
        b = build(mode)
        b.load_state_dict(a.state_dict(), strict=True)
        if mode == "fixed_mhc":
            # Diagnostic only: recompute differentiable weights at the baseline expert IDs.
            for idx, layer in enumerate(b.layers):

                def fix(mod, inputs, out, idx=idx):
                    logits = out[0]
                    ids = routes[idx].to(logits.device)
                    weights = mod.score_fn(logits).gather(1, ids)
                    weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
                    return logits, weights * mod.routed_scaling_factor, ids

                layer.mlp.gate.register_forward_hook(fix)
        chosen = capture(b)
        z, v, h = run(b)
        assert g.keys() == h.keys()
        report = {
            "rank": rank,
            "output": rel(y, z),
            "input_grad": rel(u, v),
            "count": len(g),
            "grad_l2": rel(
                torch.cat([p.flatten() for p in g.values()]),
                torch.cat([p.flatten() for p in h.values()]),
            ),
            "changed_routes": [
                (i != j).any(-1).sum().item() for i, j in zip(routes, chosen)
            ],
            "largest_grad_deltas": sorted(
                [(float((g[k] - h[k]).norm()), k) for k in g], reverse=True
            )[:3],
        }
        print("STACK", mode, report, flush=True)
        reports[mode] = report
    (Path(__file__).parent / "results" / f"{prefix}ablation_{rank}.json").write_text(
        json.dumps(reports, allow_nan=False, indent=2)
    )
clear_parallel_state()
dist.destroy_process_group()
