import torch

from ark.qwen35.cache import ArkKVLayer, cache_report, forward_chunked, make_ark_cache
from ark.qwen35.convert import set_policy


def _full_logits(model, ids):
    with torch.no_grad():
        return model(input_ids=ids, use_cache=False).logits


def test_keep_all_chunked_prefill_equals_original(tiny_pair):
    orig, ark_model, _ = tiny_pair
    torch.manual_seed(0)
    ids = torch.randint(0, 101, (2, 37))
    ref = _full_logits(orig, ids)
    cache = make_ark_cache(ark_model, keep=1.0, window=4, n_sink=2)
    got = forward_chunked(ark_model, ids, cache, chunk=8, logits_from=0)
    torch.testing.assert_close(got, ref, atol=2e-4, rtol=2e-4)


def test_keep_all_decode_equals_original(tiny_pair):
    orig, ark_model, _ = tiny_pair
    torch.manual_seed(1)
    ids = torch.randint(0, 101, (1, 20))
    ref = _full_logits(orig, ids)
    cache = make_ark_cache(ark_model, keep=1.0, window=4, n_sink=2)
    got = [forward_chunked(ark_model, ids[:, :12], cache, chunk=5, logits_from=0)]
    for t in range(12, 20):
        got.append(forward_chunked(ark_model, ids[:, t:t + 1], cache, chunk=1, logits_from=0))
    torch.testing.assert_close(torch.cat(got, 1), ref, atol=2e-4, rtol=2e-4)


def test_compressed_cache_matches_dense_reference(tiny_pair):
    """With eviction active, the cached model must equal a dense model in which every query sees exactly the
    entries the cache held when that query was processed (sinks | kept | window of the past, plus its chunk)."""
    _, ark_model, arks = tiny_pair
    torch.manual_seed(2)
    T, chunk, keep, W, S = 40, 8, 0.3, 4, 2
    ids = torch.randint(0, 101, (2, T))
    cache = make_ark_cache(ark_model, keep=keep, window=W, n_sink=S)
    vis = {a.layer_idx: torch.zeros(2, a.n_kv, T, T, dtype=torch.bool) for a in arks}
    outs = []
    for s in range(0, T, chunk):
        e = min(T, s + chunk)
        for a in arks:
            layer = cache.layers[a.layer_idx]
            if layer.pos is not None:
                for b in range(2):
                    for g in range(a.n_kv):
                        vis[a.layer_idx][b, g, s:e, layer.pos[b, g]] = True
            vis[a.layer_idx][:, :, s:e, s:e] |= torch.tril(torch.ones(e - s, e - s, dtype=torch.bool))
        outs.append(forward_chunked(ark_model, ids[:, s:e], cache, chunk=chunk, logits_from=0))
        for a in arks:  # memory invariant
            l = cache.layers[a.layer_idx]
            assert l.entries() <= S + W + int(keep * l.n_seen)
    got = torch.cat(outs, 1)
    assert any((~v).any() for v in vis.values()), "test must evict something"
    ark_model.config._attn_implementation = "eager"
    set_policy(ark_model, "all_kv")
    for a in arks:
        a.visible_mask = vis[a.layer_idx]
    try:
        ref = _full_logits(ark_model, ids)
    finally:
        for a in arks:
            a.visible_mask = None
    torch.testing.assert_close(got, ref, atol=2e-4, rtol=2e-4)
    rep = cache_report(cache)
    assert rep["attn_kv_bytes"] > 0 and all(n <= S + W + int(keep * T) for n in rep["attn_entries_per_group"])


def test_kept_set_is_topk_of_candidates():
    """Single chunk: kept = top int(keep*T) router scores among tokens outside sinks and window."""
    torch.manual_seed(3)
    B, G, T, hd = 1, 2, 50, 4
    layer = ArkKVLayer(keep=0.2, window=5, n_sink=3)
    score = torch.randn(B, G, T)
    layer.append(torch.randn(B, G, T, hd), torch.randn(B, G, T, hd), score)
    for g in range(G):
        kept = set(layer.pos[0, g, 3:3 + layer.n_kept].tolist())
        want = set((score[0, g, 3:T - 5].topk(int(0.2 * T)).indices + 3).tolist())
        assert kept == want
    assert layer.entries() == 3 + int(0.2 * T) + 5


def test_expected_length_gives_global_topk_over_chunks():
    """With the final length announced, chunked appends keep exactly the global top-k of the candidates."""
    torch.manual_seed(4)
    B, G, T, hd, keep, W, S = 1, 2, 60, 4, 0.2, 5, 3
    from ark.qwen35.cache import ArkKVLayer
    layer = ArkKVLayer(keep=keep, window=W, n_sink=S)
    layer.expected = T
    score = torch.randn(B, G, T)
    for s in range(0, T, 7):
        e = min(T, s + 7)
        layer.append(torch.randn(B, G, e - s, hd), torch.randn(B, G, e - s, hd), score[:, :, s:e])
        assert layer.entries() <= S + W + int(keep * T)
    for g in range(G):
        kept = set(layer.pos[0, g, S:S + layer.n_kept].tolist())
        assert kept == set((score[0, g, S:T - W].topk(int(keep * T)).indices + S).tolist())


def test_decode_with_eviction_matches_dense_reference(tiny_pair):
    """Prefill then token-by-token decode with eviction active: each step sees exactly the entries the cache held
    before it, plus itself (the in-place stage/commit decode path)."""
    _, ark_model, arks = tiny_pair
    torch.manual_seed(5)
    T, P, keep, W, S = 40, 12, 0.25, 4, 2
    ids = torch.randint(0, 101, (2, T))
    cache = make_ark_cache(ark_model, keep=keep, window=W, n_sink=S)
    vis = {a.layer_idx: torch.zeros(2, a.n_kv, T, T, dtype=torch.bool) for a in arks}
    for a in arks:
        vis[a.layer_idx][:, :, :P, :P] = torch.tril(torch.ones(P, P, dtype=torch.bool))
    outs = [forward_chunked(ark_model, ids[:, :P], cache, chunk=P, logits_from=0)]
    for t in range(P, T):
        for a in arks:
            l = cache.layers[a.layer_idx]
            for b in range(2):
                for g in range(a.n_kv):
                    vis[a.layer_idx][b, g, t, l.pos[b, g]] = True
            vis[a.layer_idx][:, :, t, t] = True
        outs.append(forward_chunked(ark_model, ids[:, t:t + 1], cache, chunk=1, logits_from=0))
        for a in arks:
            l = cache.layers[a.layer_idx]
            assert l.entries() <= S + W + int(keep * l.n_seen)
    got = torch.cat(outs, 1)
    assert any((~v[:, :, P:, :]).tril(-1).any() for v in vis.values()), "test must evict during decode"
    ark_model.config._attn_implementation = "eager"
    set_policy(ark_model, "all_kv")
    for a in arks:
        a.visible_mask = vis[a.layer_idx]
    try:
        ref = _full_logits(ark_model, ids)
    finally:
        for a in arks:
            a.visible_mask = None
    torch.testing.assert_close(got, ref, atol=2e-4, rtol=2e-4)


def test_decode_kept_set_matches_streaming_rule():
    """stage/commit keeps the same set as the rule 'sinks + window + top-budget candidates, evicting the lowest'."""
    torch.manual_seed(6)
    B, G, T, P, hd, keep, W, S = 2, 3, 80, 20, 4, 0.2, 5, 3
    layer = ArkKVLayer(keep=keep, window=W, n_sink=S, slack=2)  # small slack also exercises _grow
    score = torch.randn(B, G, T)
    layer.append(torch.randn(B, G, P, hd), torch.randn(B, G, P, hd), score[:, :, :P])
    ref = [[set(layer.pos[b, g].tolist()) for g in range(G)] for b in range(B)]
    for t in range(P, T):
        layer.stage(torch.randn(B, G, 1, hd), torch.randn(B, G, 1, hd), score[:, :, t:t + 1])
        layer.commit()
        budget = int(keep * (t + 1))
        for b in range(B):
            for g in range(G):
                s = ref[b][g] | {t}
                cand = [p for p in s if S <= p < t + 1 - W]
                if len(cand) > budget:
                    s.discard(min(cand, key=lambda p: score[b, g, p].item()))
                ref[b][g] = s
                got = layer.pos[b, g].tolist()
                assert len(got) == len(set(got)) and set(got) == s
