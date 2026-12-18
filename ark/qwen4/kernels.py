"""Sparse block attention over the Ark cache: each query attends only to its selected 4-token blocks.

Keys live in two buffers, so the stored cache is never copied:
    store  K_s, V_s [B, G, n, 4, hd]    compacted cache blocks (global block ids 0 .. n-1)
    region K_r, V_r [B, G, L, hd]       tail + current chunk (global block id n + j = tokens 4j .. 4j+3 of R)
Per query: idx [B, C, S] global block ids (-1 = empty slot) and lens [B, C, S] valid tokens of each slot
(4 for complete blocks, 1-3 for the query's own unfinished block). Global token id = 4 * block + t in both
buffers, which the torch reference exploits.

`sparse_block_attn` uses the Triton kernel on CUDA (one program per (row, query, KV group), online softmax over
tiles of blocks, the 8 query heads of a group share each K/V load) and the torch reference elsewhere.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:  # macOS
    HAS_TRITON = False

BLOCK = 4


def sparse_block_attn_ref(q, k_s, v_s, k_r, v_r, idx, lens, scale, k_scale=None, v_scale=None):
    """Reference. q [B, H, C, hd]; returns [B, H, C, hd]. FP8 store: k_s/v_s float8 with scales [B, G, n, 4]."""
    if k_scale is not None:
        k_s = (k_s.float() * k_scale.float()[..., None]).to(k_r.dtype)
        v_s = (v_s.float() * v_scale.float()[..., None]).to(v_r.dtype)
    B, H, C, hd = q.shape
    G = k_r.shape[1]
    keys = k_r if k_s is None else torch.cat([k_s.reshape(B, G, -1, hd), k_r], 2)
    vals = v_r if v_s is None else torch.cat([v_s.reshape(B, G, -1, hd), v_r], 2)
    S = idx.shape[-1]
    t = torch.arange(BLOCK, device=q.device)
    tok = (idx.clamp_min(0)[..., None] * BLOCK + t).reshape(B, C, S * BLOCK)  # [B, C, S*4]
    valid = ((idx[..., None] >= 0) & (t < lens[..., None])).reshape(B, C, S * BLOCK)
    tok = tok.clamp_max(keys.shape[2] - 1)
    gi = tok[:, None, :, :, None].expand(B, G, C, S * BLOCK, hd)
    kg = keys[:, :, None].expand(B, G, C, keys.shape[2], hd).gather(3, gi)  # [B, G, C, S*4, hd]
    vg = vals[:, :, None].expand(B, G, C, vals.shape[2], hd).gather(3, gi)
    qg = q.reshape(B, G, H // G, C, hd)
    s = torch.einsum("bgrcd,bgctd->bgrct", qg.float(), kg.float()) * scale
    s = s.masked_fill(~valid[:, None, None], float("-inf"))
    p = torch.softmax(s, -1).nan_to_num(0.0)
    out = torch.einsum("bgrct,bgctd->bgrcd", p, vg.float())
    return out.reshape(B, H, C, hd).to(q.dtype)


if HAS_TRITON:
    @triton.jit
    def _sparse_block_attn_kernel(
        Q, KS, VS, KSC, VSC, KR, VR, IDX, LENS, OUT,
        C, S, n_store, scale,
        sq_b, sq_h, sq_c,
        sks_b, sks_g, sks_n, sks_t,
        skr_b, skr_g, skr_t,
        si_b, si_c,
        so_b, so_h, so_c,
        ssc_b, ssc_g, ssc_n,
        R: tl.constexpr, RP: tl.constexpr, HD: tl.constexpr, BS: tl.constexpr, IS_FP8: tl.constexpr,
    ):
        pid = tl.program_id(0)
        g = tl.program_id(1)
        b = pid // C
        c = pid % C
        offs_h = tl.arange(0, RP)
        hmask = offs_h < R
        offs_d = tl.arange(0, HD)
        q = tl.load(Q + b * sq_b + (g * R + offs_h)[:, None] * sq_h + c * sq_c + offs_d[None, :],
                    mask=hmask[:, None], other=0.0)
        m_i = tl.full([RP], -1e30, dtype=tl.float32)
        l_i = tl.zeros([RP], dtype=tl.float32)
        acc = tl.zeros([RP, HD], dtype=tl.float32)
        offs_t = tl.arange(0, BS * 4)
        tin = offs_t % 4
        for s0 in range(0, S, BS):
            slot = s0 + offs_t // 4
            smask = slot < S
            blk = tl.load(IDX + b * si_b + c * si_c + slot, mask=smask, other=-1)
            ln = tl.load(LENS + b * si_b + c * si_c + slot, mask=smask, other=0)
            valid = (blk >= 0) & (tin < ln)
            in_store = blk < n_store
            blk_s = tl.where(valid & in_store, blk, 0)
            row_r = tl.where(valid & (~in_store), (blk - n_store) * 4 + tin, 0)
            off_s = b * sks_b + g * sks_g + blk_s.to(tl.int64) * sks_n + tin * sks_t
            off_r = b * skr_b + g * skr_g + row_r.to(tl.int64) * skr_t
            ms = (valid & in_store)[:, None]
            mr = (valid & (~in_store))[:, None]
            k_st = tl.load(KS + off_s[:, None] + offs_d[None, :], mask=ms, other=0.0).to(tl.float32)
            if IS_FP8:
                off_sc = b * ssc_b + g * ssc_g + blk_s.to(tl.int64) * ssc_n + tin
                k_st = k_st * tl.load(KSC + off_sc, mask=valid & in_store, other=0.0).to(tl.float32)[:, None]
            k = (k_st + tl.load(KR + off_r[:, None] + offs_d[None, :], mask=mr, other=0.0).to(tl.float32)).to(q.dtype)
            qk = tl.dot(q, tl.trans(k)) * scale  # [RP, BS*4]
            qk = tl.where(valid[None, :], qk, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(qk, 1))
            p = tl.exp(qk - m_new[:, None])
            alpha = tl.exp(m_i - m_new)
            l_i = l_i * alpha + tl.sum(p, 1)
            v_st = tl.load(VS + off_s[:, None] + offs_d[None, :], mask=ms, other=0.0).to(tl.float32)
            if IS_FP8:
                v_st = v_st * tl.load(VSC + off_sc, mask=valid & in_store, other=0.0).to(tl.float32)[:, None]
            v = (v_st + tl.load(VR + off_r[:, None] + offs_d[None, :], mask=mr, other=0.0).to(tl.float32)).to(q.dtype)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new
        out = acc / tl.maximum(l_i, 1e-30)[:, None]
        tl.store(OUT + b * so_b + (g * R + offs_h)[:, None] * so_h + c * so_c + offs_d[None, :],
                 out.to(OUT.dtype.element_ty), mask=hmask[:, None])


def sparse_block_attn(q, k_s, v_s, k_r, v_r, idx, lens, scale, force_ref: bool = False, block_tile: int | None = None,
                      num_stages: int | None = None, k_scale=None, v_scale=None):
    if force_ref or not (HAS_TRITON and q.is_cuda):
        return sparse_block_attn_ref(q, k_s, v_s, k_r, v_r, idx, lens, scale, k_scale, v_scale)
    B, H, C, hd = q.shape
    G = k_r.shape[1]
    R = H // G
    q = q.contiguous()
    k_r, v_r = k_r.contiguous(), v_r.contiguous()
    is_fp8 = k_scale is not None
    if k_s is None:  # nothing stored yet: dummy store (never read: every id >= n_store = 0)
        k_s = v_s = k_r.new_zeros(B, G, 1, BLOCK, hd)
        n_store, is_fp8 = 0, False
    else:
        k_s, v_s = k_s.contiguous(), v_s.contiguous()
        n_store = k_s.shape[2]
    if is_fp8:
        k_scale, v_scale = k_scale.contiguous(), v_scale.contiguous()
    else:
        k_scale = v_scale = k_r.new_zeros(1, 1, 1, BLOCK)
    idx = idx.to(torch.int32).contiguous()
    lens = lens.to(torch.int32).contiguous()
    out = torch.empty_like(q)
    grid = (B * C, G)
    # Shared memory per stage ~ 2 * (4 * block_tile) * hd * bytes (K and V tiles): keep it under ~99 KB (SM120).
    if block_tile is None:
        block_tile = max(1, min(16, 4096 // (hd * q.element_size())))
    if num_stages is None:
        num_stages = 2 if 2 * 2 * 4 * block_tile * hd * q.element_size() <= 64 * 1024 else 1
    _sparse_block_attn_kernel[grid](
        q, k_s, v_s, k_scale, v_scale, k_r, v_r, idx, lens, out,
        C, idx.shape[-1], n_store, scale,
        q.stride(0), q.stride(1), q.stride(2),
        k_s.stride(0), k_s.stride(1), k_s.stride(2), k_s.stride(3),
        k_r.stride(0), k_r.stride(1), k_r.stride(2),
        idx.stride(0), idx.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        k_scale.stride(0), k_scale.stride(1), k_scale.stride(2),
        R=R, RP=max(16, triton.next_power_of_2(R)), HD=hd, BS=block_tile, IS_FP8=is_fp8,
        num_warps=4, num_stages=num_stages,
    )
    return out
