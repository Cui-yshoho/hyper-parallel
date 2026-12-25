"""DeepSeek-V4.1 router and attention-to-FFN forward/backward benchmark."""

import json
import os
import statistics
import time
from pathlib import Path

import torch
import torch_npu
from veomni.models.seed_omni.modules.deepseek_v41.llm.configuration import (
    DeepseekV41LlmConfig,
)
from veomni.models.seed_omni.modules.deepseek_v41.llm.modeling import (
    DeepseekV4RMSNorm,
    DeepseekV41HyperConnection,
    DeepseekV41TopKRouter,
)
from veomni.ops import VeomniOp

torch.npu.set_device(0)
torch.npu.config.allow_internal_format = False
torch.manual_seed(42)
torch.npu.manual_seed_all(42)
root = Path(__file__).resolve().parent / "results"
root.mkdir(exist_ok=True)
T = int(os.getenv("TOKENS", "8192"))
cfg = DeepseekV41LlmConfig()
H = cfg.hidden_size
print("GEOMETRY", H, T, cfg.num_local_experts, cfg.num_experts_per_tok, flush=True)


def rand(*shape, dtype=torch.float32, scale=1.0):
    return (
        (torch.randn(*shape, device="npu", dtype=torch.float32) * scale)
        .to(dtype)
        .requires_grad_()
    )


def err(x, y):
    x = x.detach().cpu().float()
    y = y.detach().cpu().float()
    return ((x - y).norm() / x.norm().clamp_min(1e-12)).item()


def compare(name, base, fused, inputs, labels, gate=False):
    def run(fn):
        outputs = fn()
        if gate:
            logits, w, ids = outputs
            idx = ids.argsort(-1)
            return logits, w.gather(1, idx), ids.gather(1, idx)
        return outputs

    a = run(base)
    b = run(fused)
    report = {}
    if gate:
        report["mismatched_routes"] = (a[-1] != b[-1]).any(-1).sum().item()
        a, b = a[:-1], b[:-1]
    upstream = [torch.randn_like(x) for x in a]
    ga = torch.autograd.grad(a, inputs, upstream)
    gb = torch.autograd.grad(b, inputs, upstream)
    report["outputs"] = [err(x, y) for x, y in zip(a, b)]
    report["gradients"] = {label: err(x, y) for label, x, y in zip(labels, ga, gb)}
    print(name, report, flush=True)
    if gate:
        # Generate the same gradient per expert regardless of the backend's Top-K order.
        full = torch.randn_like(a[0])
        ug = [upstream[0], full]

    def step(fn):
        out = fn()
        if gate:
            torch.autograd.grad(out[:2], inputs, (ug[0], ug[1].gather(1, out[2])))
        else:
            torch.autograd.grad(out, inputs, upstream)

    for _ in range(5):
        step(base)
        step(fused)
    report["times_ms"] = {"base": [], "fused": []}
    for i in range(6):
        for key, fn in [("base", base), ("fused", fused)][:: (-1) ** i]:
            torch.npu.synchronize()
            t = time.perf_counter()
            for _ in range(10):
                step(fn)
            torch.npu.synchronize()
            report["times_ms"][key].append((time.perf_counter() - t) * 100)
    report["median_ms"] = {
        k: statistics.median(v) for k, v in report["times_ms"].items()
    }
    print(name, report["median_ms"], flush=True)
    (root / f"{name}_{T}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )


def gate():
    m = DeepseekV41TopKRouter(cfg).to("npu")
    with torch.no_grad():
        m.e_score_correction_bias.uniform_(-0.05, 0.05)
        m.e_score_correction_bias_vl.uniform_(-0.05, 0.05)
    alt = DeepseekV41TopKRouter(
        DeepseekV41LlmConfig(
            ops_implementation={"moe_router_implementation": "fused_hyper_megagate"}
        )
    ).to("npu")
    alt.load_state_dict(m.state_dict())
    alt.weight = m.weight
    assert alt.veomni_moe_router.impl == "fused_hyper_megagate"
    x = rand(1, T, H, dtype=torch.bfloat16)
    for name, mask in [
        ("text", None),
        ("mixed", (torch.arange(T, device="npu") % 3 == 0).view(1, T)),
    ]:
        compare(
            "gate_" + name,
            lambda: m(x, mask),
            lambda: alt(x, mask),
            (x, m.weight),
            ["input", "weight"],
            True,
        )


def mhc():
    hc = DeepseekV41HyperConnection(cfg).to("npu")
    norm = DeepseekV4RMSNorm(H, cfg.rms_norm_eps, cfg).to("npu", dtype=torch.bfloat16)
    out = rand(1, T, H, dtype=torch.bfloat16)
    r = rand(1, T, 4, H, dtype=torch.bfloat16)
    pre = torch.sigmoid(rand(1, T, 4)).detach().requires_grad_()
    post = (2 * torch.sigmoid(rand(1, T, 4))).detach().requires_grad_()
    comb = rand(1, T, 4, 4).softmax(-1).detach().requires_grad_()
    args = (out, r, pre, post, comb, hc.fn, hc.scale, hc.base, norm.weight)
    op = VeomniOp("mhc", "shifted", "fused_hyper_megamhc")

    def eager():
        res = hc.veomni_mhc_post(out, r, post, comb)
        a, b, c, d = hc(res, pre)
        return res, a, b, c, norm(d)

    def fused():
        return op(*args, hc_eps=cfg.hc_eps, norm_eps=cfg.rms_norm_eps)

    if os.getenv("CANN_COMPARE") == "1":
        from veomni.ops.kernels.mhc.pre.cann import premix_supported

        print("CANN_PREMIX", premix_supported(), flush=True)
        hc.veomni_mhc_post = VeomniOp("mhc", "post", "cann")
        hc.veomni_mhc_pre = VeomniOp("mhc", "pre", "cann")
        norm.veomni_rms_norm = VeomniOp("rms_norm", "deepseek_v4", "torch_npu")
    compare(
        "mhc_cann" if os.getenv("CANN_COMPARE") == "1" else "mhc",
        eager,
        fused,
        args,
        ["out", "residual", "pre", "post", "comb", "fn", "scale", "base", "norm"],
    )


for test in (mhc,) if os.getenv("CANN_COMPARE") == "1" else (gate, mhc):
    try:
        test()
    except Exception:
        import traceback

        traceback.print_exc()
        if test is mhc:
            raise
        failed = True
if globals().get("failed"):
    raise RuntimeError("gate failed")
