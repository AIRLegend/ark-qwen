import math

import pytest
import torch

from ark.qwen35.convert import calibrate_routers, set_policy
from ark.budget import BudgetController, budget_loss

from .conftest import rope


def ids(B=2, T=40, seed=1):
    return torch.randint(0, 101, (B, T), generator=torch.Generator().manual_seed(seed))


# ---------------------------------------------------------------- exactness
def test_all_kv_reproduces_original_model(tiny_pair):
    orig, ark_model, _ = tiny_pair
    set_policy(ark_model, "all_kv")
    x = ids()
    with torch.no_grad():
        a = orig(input_ids=x, use_cache=False).logits
        b = ark_model(input_ids=x, use_cache=False).logits
    torch.testing.assert_close(b, a, atol=1e-5, rtol=1e-5)


def naive_recurrent_readout(ark, p, r):
    """Explicit two-memory Ark readout (paper Eq. 5/6) in float64, one time step at a time."""
    q, k, v = p["q"].double(), p["k"].double(), p["v"].double()
    pq, pk = p["phi_q"].double(), p["phi_k"].double()
    logf = torch.diff(p["L"].double(), dim=-1, prepend=torch.zeros_like(p["L"][..., :1]).double())
    B, H, T, hd = q.shape
    out = torch.zeros(B, H, T, hd, dtype=torch.float64)
    for b in range(B):
        for g in range(ark.n_kv):
            S = torch.zeros(hd, hd, dtype=torch.float64)
            z = torch.zeros(hd, dtype=torch.float64)
            retained = []
            for t in range(T):
                f = logf[b, g, t].exp()
                lin_w = 0.0 if r[b, g, t] else 1.0
                S = f * S + lin_w * torch.outer(pk[b, g, t], v[b, g, t])
                z = f * z + lin_w * pk[b, g, t]
                if r[b, g, t]:
                    retained.append(t)
                for rr in range(ark.n_rep):
                    h = g * ark.n_rep + rr
                    c = ark.lin_bias[h].double().exp()
                    num = c * (pq[b, h, t] @ S)
                    den = c * (pq[b, h, t] @ z)
                    for j in retained:
                        w = torch.exp(q[b, h, t] @ k[b, g, j] * ark.scaling)
                        num = num + w * v[b, g, j]
                        den = den + w
                    out[b, h, t] = num / den
    return out


def test_single_softmax_equals_two_memory_recurrence(tiny_pair):
    _, ark_model, arks = tiny_pair
    ark = arks[0]
    set_policy(ark_model, "learned")
    torch.manual_seed(3)
    x = torch.randn(2, 24, 64)
    with torch.no_grad():
        p = ark.project(x, rope(ark_model, x))
        r = ark.route(p, 2, 24, x.device)
        assert 0 < r.float().mean() < 1, "test needs a mix of both memories"
        fast = ark.readout(p, r)
        slow = naive_recurrent_readout(ark, p, r)
    torch.testing.assert_close(fast.double(), slow, atol=1e-4, rtol=1e-4)


def test_query_chunking_matches_dense(tiny_pair):
    _, ark_model, arks = tiny_pair
    set_policy(ark_model, "learned")
    x = ids(T=50)
    with torch.no_grad():
        dense = ark_model(input_ids=x, use_cache=False).logits
        for a in arks:
            a.query_chunk = 7
        chunked = ark_model(input_ids=x, use_cache=False).logits
    torch.testing.assert_close(chunked, dense, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("policy,kw,linear", [
    ("learned", {}, True),
    ("random", {"keep_frac": 0.2}, True),
    ("random", {"keep_frac": 0.2}, False),
    ("streaming", {"keep_frac": 0.2, "n_sink": 2}, False),
    ("all_linear", {}, True),
    ("learned", {"window": 8, "n_sink": 2}, True),
    ("streaming", {"keep_frac": 0.2}, True),
])
def test_causality_and_finiteness(tiny_pair, policy, kw, linear):
    _, ark_model, _ = tiny_pair
    set_policy(ark_model, policy, linear_branch=linear, **kw)
    x = ids(B=1, T=30)
    x2 = x.clone()
    x2[0, 20] = (x2[0, 20] + 1) % 101
    with torch.no_grad():
        a = ark_model(input_ids=x, use_cache=False).logits
        b = ark_model(input_ids=x2, use_cache=False).logits
    assert torch.isfinite(a).all()
    torch.testing.assert_close(a[:, :20], b[:, :20], atol=1e-5, rtol=1e-5)
    assert not torch.allclose(a[:, 20:], b[:, 20:])


def test_eviction_at_full_keep_equals_original(tiny_pair):
    orig, ark_model, _ = tiny_pair
    set_policy(ark_model, "random", linear_branch=False, keep_frac=1.0)
    x = ids()
    with torch.no_grad():
        torch.testing.assert_close(ark_model(input_ids=x, use_cache=False).logits,
                                   orig(input_ids=x, use_cache=False).logits, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------- routing & losses
def test_calibration_hits_keep_fraction(tiny_pair):
    _, ark_model, arks = tiny_pair
    x = ids(B=4, T=64)
    calibrate_routers(ark_model, x, keep_frac=0.1)
    set_policy(ark_model, "learned")
    with torch.no_grad():
        ark_model(input_ids=x, use_cache=False)
    for a in arks:
        assert abs(a.stash["route"].float().mean().item() - 0.1) < 0.02


def test_router_gets_only_router_loss_gradients(tiny_pair):
    _, ark_model, arks = tiny_pair
    set_policy(ark_model, "learned")
    for a in arks:
        a.compute_router_loss = True
    x = ids()
    out = ark_model(input_ids=x, use_cache=False).logits
    # LM-style loss: must not reach the router
    out.pow(2).mean().backward(retain_graph=True)
    for a in arks:
        assert a.router.weight.grad is None or a.router.weight.grad.abs().sum() == 0
        assert a.q_lora_B.weight.grad.abs().sum() > 0
    ark_model.zero_grad(set_to_none=True)
    # approx + budget losses: reach the router and nothing else
    approx = sum(a.stash["approx_loss"] for a in arks)
    bud, _ = budget_loss([a.stash["r_soft"] for a in arks], target_lin=0.9)
    (approx + bud).backward()
    for a in arks:
        assert a.router.weight.grad.abs().sum() > 0
        assert a.q_lora_B.weight.grad is None
        assert a.base.q_proj.weight.grad is None


def test_budget_loss_and_controller():
    r = torch.full((2, 2, 10), 0.9)  # everything retained -> linear fraction 0
    loss, c = budget_loss([r], target_lin=0.9)
    assert math.isclose(loss.item(), 0.81, rel_tol=1e-5) and torch.all(c == 0)
    r = torch.full((2, 2, 10), 0.1)  # everything compressed -> no penalty
    loss, c = budget_loss([r], target_lin=0.9)
    assert loss.item() == 0 and torch.all(c == 1)
    ctl = BudgetController(target_lin=0.9, lam0=1.0)
    assert ctl.update(0.0) > 1.0  # too little compression -> lambda grows
    ctl2 = BudgetController(target_lin=0.9, lam0=1.0)
    assert ctl2.update(1.0) < 1.0  # enough compression -> lambda shrinks


def test_window_covering_everything_equals_original(tiny_pair):
    orig, ark_model, _ = tiny_pair
    set_policy(ark_model, "learned", window=10_000)
    x = ids()
    with torch.no_grad():
        torch.testing.assert_close(ark_model(input_ids=x, use_cache=False).logits,
                                   orig(input_ids=x, use_cache=False).logits, atol=1e-5, rtol=1e-5)


def test_snapkv_prefill_is_exact_and_budget_respected(tiny_pair):
    orig, ark_model, arks = tiny_pair
    x = ids(B=1, T=40)
    set_policy(ark_model, "snapkv", linear_branch=False, prefill_len=30, budget=12, obs_window=4)
    with torch.no_grad():
        a = ark_model(input_ids=x, use_cache=False).logits
        b = orig(input_ids=x, use_cache=False).logits
    torch.testing.assert_close(a[:, :30], b[:, :30], atol=1e-5, rtol=1e-5)  # prompt: full attention
    assert not torch.allclose(a[:, 30:], b[:, 30:])  # generation: compressed cache
    for ar in arks:
        kept_prompt = ar.stash["route"][:, :, :30].sum(-1)
        assert torch.all(kept_prompt == 12)


def test_router_loss_with_per_sequence_query_positions(tiny_pair):
    _, ark_model, arks = tiny_pair
    set_policy(ark_model, "learned", window=4, n_sink=1)
    for a in arks:
        a.compute_router_loss = True
        a.extra_query_positions = torch.tensor([[39, 38, 10], [5, 39, 20]])
    ark_model(input_ids=ids(), use_cache=False)
    loss = sum(a.stash["approx_loss"] for a in arks)
    assert torch.isfinite(loss) and loss > 0
    loss.backward()
    assert all(a.router.weight.grad.abs().sum() > 0 for a in arks)


def test_synthetic_retrieval_sequences():
    import numpy as np
    from transformers import AutoTokenizer
    from ark.qwen35.synthetic import SyntheticRetrieval

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B-Base")
    filler = np.asarray(tok("The weather was mild and the river ran slowly past the old mill. " * 400)["input_ids"])
    gen = SyntheticRetrieval(tok, filler, seq_len=1024, eos_id=tok.eos_token_id, seed=0)
    for _ in range(20):
        ids_, pos = gen.sample()
        assert ids_.shape == (1024,) and len(pos) > 0 and max(pos) < 1023
        # every query position predicts a token that also appears earlier, inside an inserted fact
        for t in pos:
            assert ids_[t + 1] in set(ids_[: t - 5].tolist())
