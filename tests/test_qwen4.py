import pytest
import torch

import transformers.models.qwen4_moe.modeling_qwen4_moe as q4
from ark.qwen4.model import (ArkBlockLayer, convert, forward_chunked, make_ark_cache, restore_attn_impl,
                             set_backend, set_expected_length, stable_topk)
from ark.qwen4.load import tiny_model


@pytest.fixture
def deterministic_hf(monkeypatch):
    def det(scores, budget, deterministic=False):
        return stable_topk(scores, budget)
    monkeypatch.setattr(q4, "select_topk_indices", det)


def _pair(budget=16, layers=8, seed=0):
    m = tiny_model(seed=seed, vocab=1000, budget=budget, layers=layers)
    arks = convert(m)
    return m, arks


def _full(m, ids):
    restore_attn_impl(m, "eager")
    with torch.no_grad():
        return m(input_ids=ids, use_cache=False).logits


@pytest.mark.parametrize("backend", ["mask", "sparse"])
@pytest.mark.parametrize("chunk", [7, 64])
def test_keep_all_prefill_equals_original(deterministic_hf, chunk, backend):
    m, _ = _pair()
    set_backend(m, backend)
    ids = torch.randint(0, 1000, (2, 150), generator=torch.Generator().manual_seed(1))
    ref = _full(m, ids)
    cache = make_ark_cache(m, keep=1.0, window=8)
    got = forward_chunked(m, ids, cache, chunk=chunk, logits_from=0)
    torch.testing.assert_close(got, ref, atol=2e-4, rtol=2e-4)


@pytest.mark.parametrize("backend", ["mask", "sparse"])
def test_keep_all_decode_equals_original(deterministic_hf, backend):
    m, _ = _pair()
    set_backend(m, backend)
    ids = torch.randint(0, 1000, (1, 120), generator=torch.Generator().manual_seed(2))
    ref = _full(m, ids)
    cache = make_ark_cache(m, keep=1.0, window=8)
    got = [forward_chunked(m, ids[:, :90], cache, chunk=33, logits_from=0)]
    for t in range(90, 120):
        got.append(forward_chunked(m, ids[:, t:t + 1], cache, chunk=1, logits_from=0))
    torch.testing.assert_close(torch.cat(got, 1), ref, atol=2e-4, rtol=2e-4)


def test_eviction_memory_and_protection():
    m, arks = _pair()
    ids = torch.randint(0, 1000, (2, 400), generator=torch.Generator().manual_seed(3))
    keep, W = 0.25, 16
    cache = make_ark_cache(m, keep=keep, window=W)
    set_expected_length(cache, 400)
    out = forward_chunked(m, ids, cache, chunk=50, logits_from=0)
    assert torch.isfinite(out).all()
    for a in arks:
        l = cache.layers[a.layer_idx]
        assert isinstance(l, ArkBlockLayer) and l.n_seen == 400
        n_prot = int(l.protected(l.pos)[0].sum())
        assert l.n_blocks() - n_prot <= l.budget_blocks()
        p = l.pos[0].tolist()
        assert 0 in p and all(b in p for b in range((400 - W) // 4, 100))  # sink + window blocks kept
        assert p == sorted(p) and len(set(p)) == len(p)


def test_kept_blocks_are_global_topk_of_router_block_scores():
    """With the planned length announced, chunked prefill keeps exactly the top-budget unprotected blocks by mean
    router logit (computed independently from captured layer inputs)."""
    m, arks = _pair()
    for a in arks:
        torch.nn.init.normal_(a.router.weight, std=1.0)
    T, keep, W = 400, 0.25, 16
    ids = torch.randint(0, 1000, (1, T), generator=torch.Generator().manual_seed(4))
    restore_attn_impl(m, "eager")
    for a in arks:
        a.capture = []
    with torch.no_grad():
        m(input_ids=ids, use_cache=False)
    want = {}
    for a in arks:
        x = a.capture[0][0]
        a.capture = None
        bl = a.router_logits(x).reshape(1, -1, 4).mean(-1)[0]  # [100]
        prot = torch.zeros(T // 4, dtype=torch.bool)
        prot[0] = True
        prot[(T - W) // 4:] = True
        cand = (~prot).nonzero().squeeze(1)
        top = cand[bl[cand].topk(int(keep * T) // 4).indices]
        want[a.layer_idx] = set(top.tolist()) | set(prot.nonzero().squeeze(1).tolist())
    cache = make_ark_cache(m, keep=keep, window=W)
    set_expected_length(cache, T)
    forward_chunked(m, ids, cache, chunk=64)
    for a in arks:
        assert set(cache.layers[a.layer_idx].pos[0].tolist()) == want[a.layer_idx]


@pytest.mark.parametrize("keep", [1.0, 0.25])
def test_sparse_backend_matches_mask_backend_with_eviction(keep):
    m, _ = _pair(budget=16)
    ids = torch.randint(0, 1000, (2, 300), generator=torch.Generator().manual_seed(5))
    outs = []
    for backend in ("mask", "sparse"):
        set_backend(m, backend)
        cache = make_ark_cache(m, keep=keep, window=16)
        set_expected_length(cache, 330)
        o = [forward_chunked(m, ids[:, :270], cache, chunk=37, logits_from=0)]
        for t in range(270, 300):
            o.append(forward_chunked(m, ids[:, t:t + 1], cache, chunk=1, logits_from=0))
        outs.append(torch.cat(o, 1))
    torch.testing.assert_close(outs[1], outs[0], atol=2e-4, rtol=2e-4)


def test_sliced_selection_matches_unsliced():
    m, arks = _pair(budget=16)
    ids = torch.randint(0, 1000, (2, 260), generator=torch.Generator().manual_seed(6))
    outs = []
    for sl in (512, 5):
        for a in arks:
            a.select_slice = sl
        cache = make_ark_cache(m, keep=0.25, window=16)
        set_expected_length(cache, 260)
        outs.append(forward_chunked(m, ids, cache, chunk=97, logits_from=0))
    torch.testing.assert_close(outs[1], outs[0], atol=1e-5, rtol=1e-5)


def test_fp8_cache_is_close_and_half_the_kv_bytes():
    m, _ = _pair(budget=16)
    ids = torch.randint(0, 1000, (1, 300), generator=torch.Generator().manual_seed(7))
    outs, kv = [], []
    for fp8 in (False, True):
        cache = make_ark_cache(m, keep=0.5, window=16, kv_fp8=fp8)
        set_expected_length(cache, 300)
        outs.append(forward_chunked(m, ids, cache, chunk=64, logits_from=0))
        kv.append(sum(l.k.numel() * l.k.element_size() + l.v.numel() * l.v.element_size()
                      for l in cache.layers if isinstance(l, ArkBlockLayer)))
    assert kv[1] * next(m.parameters()).element_size() == kv[0]  # 1 byte vs the compute dtype
    p, q = outs[0].log_softmax(-1), outs[1].log_softmax(-1)
    assert float((p.exp() * (p - q)).sum(-1).mean()) < 1e-2


def test_pinned_tokens_are_never_evicted():
    from ark.qwen4.model import pin_tokens
    m, arks = _pair(budget=16)
    for a in arks:
        torch.nn.init.normal_(a.router.weight, std=1.0)
    ids = torch.randint(0, 1000, (1, 400), generator=torch.Generator().manual_seed(8))
    cache = make_ark_cache(m, keep=0.1, window=16)
    pin_tokens(cache, [(100, 140), (200, 203)])
    forward_chunked(m, ids, cache, chunk=50)
    for a in arks:
        p = set(cache.layers[a.layer_idx].pos[0].tolist())
        assert set(range(25, 35)) <= p and 50 in p


def test_router_state_dict_roundtrip(tmp_path):
    from safetensors.torch import save_file
    from ark.qwen4.model import load_router, router_state_dict
    m, _ = _pair(budget=16, seed=0)
    sd = router_state_dict(m)
    save_file(sd, tmp_path / "router.safetensors")
    m2, _ = _pair(budget=16, seed=1)
    load_router(m2, str(tmp_path / "router.safetensors"))
    assert all(torch.equal(sd[k], v) for k, v in router_state_dict(m2).items())
