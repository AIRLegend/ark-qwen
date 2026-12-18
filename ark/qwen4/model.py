"""Ark router + block-level compressed KV cache for Qwen4-MoE's indexed-attention layers.

Qwen4's indexed attention stores every token's K/V. For each query, an indexer scores 4-token blocks (compressed
keys) and the query attends to its top `indexer_budget // 4` complete blocks plus its own unfinished block. Here
the cache only stores, per indexed layer,

    sink block (tokens 0-3) | kept blocks (router top-k) | blocks overlapping the last `window` tokens | unfinished tail

and the indexer runs unchanged over the stored blocks. One linear router per layer scores each token; a block's
score is the mean of its 4 token logits. The kept set is shared by both KV groups, so the indexer's compressed keys
and the KV stay aligned. With keep = 1 nothing is evicted and the model is the original model (tests/test_qwen4.py).

Attention runs on the sparse kernel (ark/qwen4/kernels.py) by default; backend "mask" is a dense-masked SDPA
reference used by the tests.

    convert(model); load_router(model, "router.safetensors")
    cache = make_ark_cache(model, keep=0.3, min_budget=4096)
    set_expected_length(cache, len(prompt) + max_new)
    pin_prompt_edges(cache, len(prompt))
    logits = forward_chunked(model, input_ids, cache)
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AttentionInterface
from transformers.cache_utils import CacheLayerMixin, DynamicCache
from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb

from .kernels import sparse_block_attn

BLOCK = 4  # == config.indexer_compress_ratio (asserted)
ATTN_IMPL = "ark_qwen4_cache"


def _no_attention(*args, **kwargs):
    raise RuntimeError("ark_qwen4_cache attention is implemented inside ArkQwen4Attention")


AttentionInterface.register(ATTN_IMPL, _no_attention)


def stable_topk(scores: torch.Tensor, k: int) -> torch.Tensor:
    """Indices of the k largest entries (ties: lower index first); -1 where the score is -inf."""
    k = min(k, scores.shape[-1])
    s, idx = scores.sort(dim=-1, descending=True, stable=True)
    s, idx = s[..., :k], idx[..., :k]
    return idx.masked_fill(s == float("-inf"), -1)


# ---------------------------------------------------------------------------------------------------------- cache
FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0


def quant_fp8(x: torch.Tensor):
    """Per-token, per-head FP8 (e4m3) with a bf16 scale over the head dim: x [..., hd] -> (q [..., hd], scale [...])."""
    scale = (x.float().abs().amax(-1) / FP8_MAX).clamp_min(1e-8)
    return (x.float() / scale[..., None]).to(FP8), scale.to(torch.bfloat16)


def _raw(t):  # FP8 tensors lack gather/cat kernels: move their bytes as uint8
    return t.view(torch.uint8) if t.dtype == FP8 else t


def _gather(t, dim, idx):
    return _raw(t).gather(dim, idx).view(t.dtype)


def _cat(a, b, dim):
    return torch.cat([_raw(a), _raw(b)], dim).view(a.dtype)


def dequant_fp8(q: torch.Tensor, scale: torch.Tensor, dtype=torch.bfloat16):
    return (q.float() * scale.float()[..., None]).to(dtype)


class ArkBlockLayer(CacheLayerMixin):
    """Compressed cache of one indexed-attention layer. Storage is block-major: K/V [B, G, nb, 4, hd].

    keep        share of the blocks seen so far (or of `expected` tokens, if set) that may stay in the cache
    min_budget  never evict below this many kept tokens
    pins        token ranges [(start, end), ...] that are never evicted (e.g. the system prompt and the question)
    kv_fp8      store blocks in FP8 e4m3 with per-token, per-head scales (k_scale, v_scale [B, G, nb, 4])
    """

    is_sliding = False
    is_compileable = False
    is_croppable = False

    def __init__(self, keep: float, window: int = 64, min_budget: int = 0, pins=None, kv_fp8: bool = False):
        super().__init__()
        self.keep, self.window, self.min_budget, self.kv_fp8 = keep, window, min_budget, kv_fp8
        self.pins = list(pins or [])
        self.n_seen = 0
        self.expected = 0
        self.k = self.v = None  # [B, G, nb, 4, hd] (FP8 if kv_fp8)
        self.k_scale = self.v_scale = None  # [B, G, nb, 4] when kv_fp8
        self.ik = None  # [B, nb, d_index] compressed indexer keys (normed, RoPE at the block start)
        self.score = None  # [B, nb] block router logits
        self.pos = None  # [B, nb] logical block index (block b holds tokens 4b..4b+3)
        # unfinished block (< 4 tokens): raw per-token states
        self.t_k = self.t_v = self.t_ik = self.t_cos = self.t_sin = self.t_logit = None

    # --- CacheLayerMixin API
    def lazy_initialization(self, key_states, value_states):
        self.is_initialized = True

    def update(self, *args, **kwargs):
        raise RuntimeError("ArkBlockLayer is filled by ArkQwen4Attention.forward_cached")

    def get_seq_length(self) -> int:
        return self.n_seen

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self.n_seen + query_length, 0

    def get_max_length(self) -> int:
        return -1

    def reset(self):
        self.__init__(self.keep, self.window, self.min_budget, self.pins, self.kv_fp8)

    # --- bookkeeping
    def n_blocks(self) -> int:
        return 0 if self.k is None else self.k.shape[2]

    def n_tail(self) -> int:
        return 0 if self.t_k is None else self.t_k.shape[2]

    def entries(self) -> int:
        return self.n_blocks() * BLOCK + self.n_tail()

    def nbytes(self) -> int:
        """K/V bytes (with FP8 scales) plus the compressed indexer keys."""
        b = 0
        for t in (self.k, self.v, self.k_scale, self.v_scale, self.ik, self.t_k, self.t_v, self.t_ik):
            if t is not None:
                b += t.numel() * t.element_size()
        return b

    def kv_bf16(self):
        """Stored K/V in the compute dtype (dequantized if FP8) - for the reference path."""
        if self.k is None or not self.kv_fp8:
            return self.k, self.v
        return dequant_fp8(self.k, self.k_scale), dequant_fp8(self.v, self.v_scale)

    def budget_blocks(self) -> int:
        return max(int(self.keep * max(self.n_seen, self.expected)), self.min_budget) // BLOCK

    def protected(self, pos: torch.Tensor) -> torch.Tensor:
        """Sink block, blocks overlapping the last `window` tokens, and pinned ranges are never evicted."""
        p = (pos == 0) | (BLOCK * (pos + 1) > self.n_seen - self.window)
        for s, e in self.pins:
            p |= (BLOCK * pos < e) & (BLOCK * (pos + 1) > s)
        return p

    @torch.no_grad()
    def add(self, k, v, ik, score, pos, tail: dict, n_new: int):
        """Append complete blocks (k, v [B, G, m, 4, hd]; ik [B, m, d]; score, pos [B, m]), replace the tail, then
        evict the lowest-scoring unprotected blocks over the budget."""
        if k.shape[2]:
            if self.kv_fp8:
                k, ks = quant_fp8(k)
                v, vs = quant_fp8(v)
            if self.k is None:
                self.k, self.v, self.ik, self.score, self.pos = k, v, ik, score.float(), pos
                if self.kv_fp8:
                    self.k_scale, self.v_scale = ks, vs
            else:
                self.k, self.v = _cat(self.k, k, 2), _cat(self.v, v, 2)
                if self.kv_fp8:
                    self.k_scale, self.v_scale = torch.cat([self.k_scale, ks], 2), torch.cat([self.v_scale, vs], 2)
                self.ik = torch.cat([self.ik, ik], 1)
                self.score = torch.cat([self.score, score.float()], 1)
                self.pos = torch.cat([self.pos, pos], 1)
        for name, t in tail.items():
            setattr(self, name, t)
        self.n_seen += n_new
        self._evict()

    def _evict(self):
        if self.k is None:
            return
        prot = self.protected(self.pos)
        n_prot = int(prot[0].sum())  # the same logical blocks are protected in every row
        n_cand = self.pos.shape[1] - n_prot
        budget = self.budget_blocks()
        if n_cand <= budget:
            return
        rank = self.score.masked_fill(prot, float("inf"))
        idx = rank.topk(n_prot + budget, dim=-1).indices
        idx = idx.gather(1, self.pos.gather(1, idx).argsort(-1))  # time order
        B, G = self.k.shape[:2]
        gi = idx[:, None, :, None, None].expand(B, G, -1, BLOCK, self.k.shape[-1])
        self.k, self.v = _gather(self.k, 2, gi), _gather(self.v, 2, gi)
        if self.kv_fp8:
            gs = idx[:, None, :, None].expand(B, G, -1, BLOCK)
            self.k_scale, self.v_scale = self.k_scale.gather(2, gs), self.v_scale.gather(2, gs)
        self.ik = self.ik.gather(1, idx[..., None].expand(-1, -1, self.ik.shape[-1]))
        self.score, self.pos = self.score.gather(1, idx), self.pos.gather(1, idx)


def set_expected_length(cache: DynamicCache, n: int):
    for l in cache.layers:
        if isinstance(l, ArkBlockLayer):
            l.expected = n


def pin_tokens(cache: DynamicCache, ranges):
    """Never evict tokens in these [start, end) ranges."""
    for l in cache.layers:
        if isinstance(l, ArkBlockLayer):
            l.pins = list(ranges)


def pin_prompt_edges(cache: DynamicCache, prompt_len: int, head: int = 64, tail: int = 512):
    """The recommended pins: the first `head` prompt tokens (system prompt) and the last `tail` (the question)."""
    pin_tokens(cache, [(0, min(head, prompt_len)), (max(0, prompt_len - tail), prompt_len)])


def make_ark_cache(model, keep: float, window: int = 64, min_budget: int = 0, kv_fp8: bool = False) -> DynamicCache:
    """A DynamicCache whose indexed-attention layers are ArkBlockLayers (the DeltaNet layers keep their own state).
    Also switches the attention implementation name so transformers builds no dense masks."""
    model.config._attn_implementation = ATTN_IMPL
    model.config.get_text_config()._attn_implementation = ATTN_IMPL
    cache = DynamicCache(config=model.config)
    for a in ark_modules(model):
        cache.layers[a.layer_idx] = ArkBlockLayer(keep, window=window, min_budget=min_budget, kv_fp8=kv_fp8)
    return cache


def restore_attn_impl(model, impl: str = "sdpa"):
    model.config._attn_implementation = impl
    model.config.get_text_config()._attn_implementation = impl


def tensor_bytes(obj, seen=None) -> int:
    """Bytes of all distinct tensors reachable through attributes / lists / dicts."""
    seen = set() if seen is None else seen
    if torch.is_tensor(obj):
        if obj.data_ptr() in seen or obj.numel() <= 1:  # skip counters / scalars
            return 0
        seen.add(obj.data_ptr())
        return obj.numel() * obj.element_size()
    if isinstance(obj, dict):
        return sum(tensor_bytes(v, seen) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(tensor_bytes(v, seen) for v in obj)
    return 0


def cache_report(cache: DynamicCache) -> dict:
    kv = sum(l.nbytes() for l in cache.layers if isinstance(l, ArkBlockLayer))
    other = sum(tensor_bytes(vars(l)) for l in cache.layers if not isinstance(l, ArkBlockLayer))
    entries = [l.entries() for l in cache.layers if isinstance(l, ArkBlockLayer)]
    return {"attn_kv_bytes": kv, "other_state_bytes": other, "attn_entries": entries}


# ------------------------------------------------------------------------------------------------------ attention
class ArkQwen4Attention(nn.Module):
    """Wraps a Qwen4MoeTextAttention (weights untouched) and adds a router, Linear(hidden, 1)."""

    def __init__(self, base: nn.Module, router_init_std: float = 0.02, init_bias: float = 0.0):
        super().__init__()
        self.base = base
        cfg = base.config
        assert cfg.indexer_compress_ratio == BLOCK and cfg.indexer_kv_heads == 1
        self.layer_idx = base.layer_idx
        self.head_dim = base.head_dim
        self.scaling = base.scaling
        self.n_kv = cfg.num_key_value_heads
        self.group_budget = cfg.indexer_budget // BLOCK
        self.router = nn.Linear(cfg.hidden_size, 1)
        nn.init.normal_(self.router.weight, std=router_init_std)
        nn.init.constant_(self.router.bias, init_bias)
        self.capture = None  # training: list to append (hidden_states, cos, sin) to
        self.select_slice = 512  # queries per indexer top-k slice (bounds peak memory)
        self.backend = "sparse"  # "sparse": gather only the selected blocks (Triton on CUDA); "mask": dense-masked SDPA

    def forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
        layer = cache.layers[self.layer_idx] if cache is not None else None
        if isinstance(layer, ArkBlockLayer):
            return self.forward_cached(hidden_states, position_embeddings, layer), None
        if self.capture is not None:
            self.capture.append((hidden_states.detach(), *position_embeddings))
        return self.base(hidden_states, position_embeddings, attention_mask=attention_mask, cache=cache, **kwargs)

    # --- projections (identical to the base layer / its indexer)
    def qkv(self, x, cos, sin):
        base, hd = self.base, self.head_dim
        B, T, _ = x.shape
        q, gate = torch.chunk(base.q_proj(x).view(B, T, -1, hd * 2), 2, dim=-1)
        q = base.q_norm(q).transpose(1, 2)
        k = base.k_norm(base.k_proj(x).view(B, T, -1, hd)).transpose(1, 2)
        v = base.v_proj(x).view(B, T, -1, hd).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        return q, k, v, gate.reshape(B, T, -1)

    def index_q_k(self, x, cos, sin):
        ix = self.base.indexer
        B, T, _ = x.shape
        q, k = torch.split(ix.index_qk_proj(x), [ix.index_n_heads * ix.index_head_dim, ix.index_head_dim], dim=-1)
        q = ix.q_layernorm(q.reshape(B, T, -1, ix.index_head_dim))
        q = apply_rotary_pos_emb(q, cos=cos, sin=sin, unsqueeze_dim=2)
        return q, k  # [B, T, Hi, di], raw token keys [B, T, di]

    def compress(self, k_tok, cos, sin):
        """[B, 4m, di] token keys (block aligned) -> [B, m, di] compressed keys, as the base indexer does."""
        ix = self.base.indexer
        kb = ix.k_layernorm(k_tok.unflatten(1, (-1, BLOCK)).float().mean(2).to(k_tok.dtype))
        c0, s0 = cos.unflatten(1, (-1, BLOCK))[:, :, 0], sin.unflatten(1, (-1, BLOCK))[:, :, 0]
        return apply_rotary_pos_emb(kb.unsqueeze(2), cos=c0, sin=s0, unsqueeze_dim=2).squeeze(2)

    def index_scores(self, qi, ki):
        """qi [B, C, Hi, di], ki [B, N, di] -> [B, C, N]."""
        s = torch.einsum("bchd,bnd->bchn", qi.float(), ki.float()).relu().sum(2)
        return s / math.sqrt(self.base.indexer.index_head_dim)

    def router_logits(self, x):
        return self.router(x.float()).squeeze(-1)  # [B, T]

    def _masked_attention(self, q, k_r, v_r, sel, layer, n, m, L, r_idx):
        """Reference path: dense token mask over [stored | R] and masked SDPA."""
        B, C = q.shape[0], q.shape[2]
        blk = torch.zeros(B, C, n + m + 1, dtype=torch.bool, device=q.device)
        blk.scatter_(-1, torch.where(sel >= 0, sel, n + m), True)
        blk = blk[..., : n + m]

        # Token mask over keys [stored blocks (4n) | R (L)], plus each query's own unfinished block.
        tok_r = torch.zeros(B, C, L, dtype=torch.bool, device=q.device)
        tok_r[..., : m * BLOCK] = blk[..., n:].repeat_interleave(BLOCK, -1)
        j = torch.arange(L, device=q.device)
        own = (j[None] >= BLOCK * ((r_idx[:, None] + 1) // BLOCK)) & (j[None] <= r_idx[:, None])  # [C, L]
        tok_r |= own
        if n:
            tok_past = blk[..., :n].repeat_interleave(BLOCK, -1)
            mask = torch.cat([tok_past, tok_r], -1)
            ks, vs = layer.kv_bf16()
            G, hd = ks.shape[1], ks.shape[-1]
            keys = torch.cat([ks.reshape(B, G, n * BLOCK, hd).to(k_r.dtype), k_r], 2)
            vals = torch.cat([vs.reshape(B, G, n * BLOCK, hd).to(v_r.dtype), v_r], 2)
        else:
            mask, keys, vals = tok_r, k_r, v_r
        out = F.scaled_dot_product_attention(q, keys, vals, attn_mask=mask[:, None], scale=self.scaling,
                                             enable_gqa=True)
        return out

    # --- cached forward
    @torch.no_grad()
    def forward_cached(self, x, position_embeddings, layer: ArkBlockLayer):
        cos, sin = position_embeddings
        B, C, _ = x.shape
        q, k, v, gate = self.qkv(x, cos, sin)
        qi, ki_tok = self.index_q_k(x, cos, sin)
        logit = self.router_logits(x)

        # New region R = unfinished tail + this chunk (block aligned at its start).
        t0 = layer.n_tail()
        if t0:
            k_r, v_r = torch.cat([layer.t_k, k], 2), torch.cat([layer.t_v, v], 2)
            ki_r = torch.cat([layer.t_ik, ki_tok], 1)
            cos_r, sin_r = torch.cat([layer.t_cos, cos], 1), torch.cat([layer.t_sin, sin], 1)
            logit_r = torch.cat([layer.t_logit, logit], 1)
        else:
            k_r, v_r, ki_r, cos_r, sin_r, logit_r = k, v, ki_tok, cos, sin, logit
        L = t0 + C
        m = L // BLOCK  # complete blocks in R
        base_block = (layer.n_seen - t0) // BLOCK
        ik_new = self.compress(ki_r[:, : m * BLOCK], cos_r[:, : m * BLOCK], sin_r[:, : m * BLOCK])

        # Indexer over [stored blocks | complete blocks of R]; R block j is visible to query i once complete.
        n = layer.n_blocks()
        ik_all = ik_new if n == 0 else torch.cat([layer.ik, ik_new], 1)
        r_idx = t0 + torch.arange(C, device=x.device)  # query index within R
        # Scores + top-k in query slices: same result, peak memory O(slice x blocks) instead of O(C x blocks).
        sels = []
        for a in range(0, C, self.select_slice):
            b = min(C, a + self.select_slice)
            scores = self.index_scores(qi[:, a:b], ik_all)  # [B, c, n + m]
            vis_new = BLOCK * (torch.arange(m, device=x.device) + 1) <= (r_idx[a:b, None] + 1)  # [c, m]
            if m:
                scores[..., n:] = scores[..., n:].masked_fill(~vis_new, float("-inf"))
            sels.append(stable_topk(scores, self.group_budget))
            del scores
        sel = torch.cat(sels, 1)  # [B, C, k]
        if self.backend == "sparse":
            own_len = (r_idx + 1) % BLOCK  # tokens of the query's own unfinished block (0: none)
            own_blk = torch.where(own_len > 0, n + r_idx // BLOCK, -1)
            idx = torch.cat([sel, own_blk[None, :, None].expand(B, C, 1)], -1)
            lens = torch.cat([torch.where(sel >= 0, BLOCK, 0), own_len[None, :, None].expand(B, C, 1)], -1)
            out = sparse_block_attn(q, layer.k, layer.v, k_r, v_r, idx, lens, self.scaling,
                                    k_scale=layer.k_scale, v_scale=layer.v_scale)
        else:
            out = self._masked_attention(q, k_r, v_r, sel, layer, n, m, L, r_idx)
        out = out.transpose(1, 2).reshape(B, C, -1) * torch.sigmoid(gate)
        out = self.base.o_proj(out)

        # Fold R into the cache.
        G, hd = k_r.shape[1], k_r.shape[-1]
        nb_k = k_r[:, :, : m * BLOCK].reshape(B, G, m, BLOCK, hd)
        nb_v = v_r[:, :, : m * BLOCK].reshape(B, G, m, BLOCK, hd)
        nb_score = logit_r[:, : m * BLOCK].reshape(B, m, BLOCK).mean(-1)
        nb_pos = (base_block + torch.arange(m, device=x.device)).expand(B, m)
        s = m * BLOCK
        tail = {"t_k": k_r[:, :, s:], "t_v": v_r[:, :, s:], "t_ik": ki_r[:, s:], "t_cos": cos_r[:, s:],
                "t_sin": sin_r[:, s:], "t_logit": logit_r[:, s:]}
        if s == L:
            tail = {name: None for name in tail}
        layer.add(nb_k, nb_v, ik_new, nb_score, nb_pos, tail, C)
        return out


# ------------------------------------------------------------------------------------------------------ helpers
def text_backbone(model):
    """The text decoder stack, for Qwen4MoeForCausalLM (.model) or Qwen4MoeForConditionalGeneration
    (.model.language_model)."""
    m = model.model if hasattr(model, "model") else model
    return m.language_model if hasattr(m, "language_model") else m


def decoder_layers(model):
    return text_backbone(model).layers


def convert(model, **kw) -> list[ArkQwen4Attention]:
    arks = []
    for layer in decoder_layers(model):
        if getattr(layer, "layer_type", None) == "indexed_attention":
            a = ArkQwen4Attention(layer.self_attn, **kw)
            a.router.to(next(layer.self_attn.parameters()).device)  # router stays fp32
            layer.self_attn = a
            arks.append(a)
    return arks


def set_backend(model, backend: str):
    for a in ark_modules(model):
        a.backend = backend


def ark_modules(model) -> list[ArkQwen4Attention]:
    return [m for m in model.modules() if isinstance(m, ArkQwen4Attention)]


def router_state_dict(model) -> dict:
    """Router weights keyed "<layer index>.<weight|bias>" (20,490 parameters for Qwen4-35B-A3B)."""
    return {f"{a.layer_idx}.{k}": v.detach().cpu() for a in ark_modules(model) for k, v in a.router.state_dict().items()}


def load_router_state_dict(model, sd: dict):
    for a in ark_modules(model):
        a.router.load_state_dict({k.split(".", 1)[1]: v for k, v in sd.items() if k.split(".")[0] == str(a.layer_idx)})


def load_router(model, path: str):
    """Load routers saved by ark.qwen4.train (.pt) or the Hugging Face release (.safetensors)."""
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        sd = load_file(path)
    else:
        sd = torch.load(path, map_location="cpu")
    load_router_state_dict(model, sd)


@torch.no_grad()
def forward_chunked(model, input_ids, cache, chunk: int = 2048, logits_from: int | None = None):
    """Prefill / decode through the cache in chunks; LM head only for positions >= logits_from (default: last)."""
    T = input_ids.shape[1]
    logits_from = T - 1 if logits_from is None else logits_from
    backbone = text_backbone(model)
    outs = []
    for s in range(0, T, chunk):
        e = min(T, s + chunk)
        h = backbone(input_ids=input_ids[:, s:e], cache=cache, use_cache=True).last_hidden_state
        if e > logits_from:
            outs.append(model.lm_head(h[:, max(0, logits_from - s):]))
    return torch.cat(outs, 1)
