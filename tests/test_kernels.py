import pytest
import torch

from ark.qwen4.kernels import HAS_TRITON, sparse_block_attn, sparse_block_attn_ref


def _case(B=2, G=2, R=8, hd=64, n=50, L=23, C=9, S=12, dtype=torch.float32, device="cpu", seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g).to(device=device, dtype=dtype)  # noqa: E731
    q, k_s, v_s, k_r, v_r = r(B, G * R, C, hd), r(B, G, n, 4, hd), r(B, G, n, 4, hd), r(B, G, L, hd), r(B, G, L, hd)
    m = L // 4
    # distinct complete blocks per query (as the indexer's top-k gives), some empty slots
    idx = torch.argsort(torch.rand(B, C, n + m, generator=g), -1)[..., :S].clone()
    idx[..., 1:][torch.rand(B, C, S - 1, generator=g) < 0.2] = -1
    lens = torch.full((B, C, S), 4)
    own = n + (L - 1) // 4  # a partial block at the end of R
    idx[..., -1] = own
    lens[..., -1] = L - 4 * ((L - 1) // 4)
    return q, k_s, v_s, k_r, v_r, idx.to(device), lens.to(device)


def _dense(q, k_s, v_s, k_r, v_r, idx, lens, scale):
    """Independent check: explicit per-query token lists."""
    B, H, C, hd = q.shape
    G = k_r.shape[1]
    keys = torch.cat([k_s.reshape(B, G, -1, hd), k_r], 2)
    vals = torch.cat([v_s.reshape(B, G, -1, hd), v_r], 2)
    out = torch.zeros_like(q)
    for b in range(B):
        for c in range(C):
            toks = sorted({4 * int(i) + t for i, ln in zip(idx[b, c], lens[b, c]) if i >= 0 for t in range(int(ln))})
            for h in range(H):
                gg = h // (H // G)
                s = (keys[b, gg, toks] @ q[b, h, c]) * scale
                out[b, h, c] = torch.softmax(s, 0) @ vals[b, gg, toks]
    return out


def test_reference_matches_explicit_loop():
    args = _case()
    torch.testing.assert_close(sparse_block_attn_ref(*args, scale=0.125), _dense(*args, scale=0.125), atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not (HAS_TRITON and torch.cuda.is_available()), reason="needs CUDA + Triton")
@pytest.mark.parametrize("shape", [dict(), dict(hd=256, R=8, n=700, L=4096 + 3, C=64, S=513), dict(C=1, S=513, n=3000, hd=256),
                                   dict(G=1, R=3, hd=32, S=5)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_triton_matches_reference(shape, dtype):
    q, k_s, v_s, k_r, v_r, idx, lens = _case(dtype=dtype, device="cuda", **shape)
    got = sparse_block_attn(q, k_s, v_s, k_r, v_r, idx, lens, scale=0.0625)
    ref = sparse_block_attn_ref(q.float(), k_s.float(), v_s.float(), k_r.float(), v_r.float(), idx, lens, scale=0.0625)
    tol = 2e-2 if dtype == torch.bfloat16 else 2e-3
    torch.testing.assert_close(got.float(), ref, atol=tol, rtol=tol)


@pytest.mark.skipif(not (HAS_TRITON and torch.cuda.is_available()), reason="needs CUDA + Triton")
@pytest.mark.parametrize("shape", [dict(), dict(hd=256, R=8, n=700, L=4096 + 3, C=64, S=513), dict(C=1, S=513, n=3000, hd=256)])
def test_triton_fp8_store_matches_reference(shape):
    from ark.qwen4.model import quant_fp8
    q, k_s, v_s, k_r, v_r, idx, lens = _case(dtype=torch.bfloat16, device="cuda", **shape)
    k8, ks = quant_fp8(k_s)
    v8, vs = quant_fp8(v_s)
    got = sparse_block_attn(q, k8, v8, k_r, v_r, idx, lens, scale=0.0625, k_scale=ks, v_scale=vs)
    ref = sparse_block_attn_ref(q.float(), k8, v8, k_r.float(), v_r.float(), idx, lens, scale=0.0625,
                                k_scale=ks, v_scale=vs)
    torch.testing.assert_close(got.float(), ref, atol=2e-2, rtol=2e-2)


def test_reference_fp8_close_to_bf16():
    from ark.qwen4.model import quant_fp8
    q, k_s, v_s, k_r, v_r, idx, lens = _case()
    k8, ks = quant_fp8(k_s)
    v8, vs = quant_fp8(v_s)
    a = sparse_block_attn_ref(q, k_s, v_s, k_r, v_r, idx, lens, 0.125)
    b = sparse_block_attn_ref(q, k8, v8, k_r, v_r, idx, lens, 0.125, ks, vs)
    assert float((a - b).abs().max()) < 0.15 and float((a - b).abs().mean()) < 0.02
