"""Benchmark-only Qwen3.5 routing restriction, applied identically to both runs."""

import torch
import torch.nn.functional as F


def restricted_forward(self, hidden_states):
    # Keep the learned router and gradients. EP rank 0 owns experts [0, 64).
    logits = F.linear(hidden_states.reshape(-1, self.hidden_dim), self.weight)
    probs = F.softmax(logits[:, :64], dtype=torch.float, dim=-1)
    weights, indices = torch.topk(probs, self.top_k, dim=-1)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    return logits, weights.to(logits.dtype), indices


def restrict_experts(model):
    routers = [
        layer for layer in model.modules()
        if any(cls.__name__ == "Qwen3_5MoeTopKRouter" for cls in type(layer).__mro__)
    ]
    assert len(routers) == 40, len(routers)
    for router in routers:
        assert (router.num_experts, router.top_k) == (256, 8)
        router.forward = restricted_forward.__get__(router)
    print("RESTRICTED_ROUTING layers=40 candidates=0:64 top_k=8", flush=True)
