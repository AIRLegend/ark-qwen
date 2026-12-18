"""Real compressed KV cache for the Ark-converted attention layers (inference only).

Per full-attention layer and KV group the cache holds exactly
    sinks   : the first `n_sink` tokens
    window  : the last `window` tokens (exact, a ring of recent context)
    kept    : the router's choice among tokens that have left the window, at most int(keep * n_seen) entries
so its size is n_sink + window + int(keep * n_seen) entries per group: the memory the paper-style evaluation
assumes, now actually allocated. Non-kept tokens are dropped (no linear state).

Selection is streaming and query-agnostic: when tokens leave the window they compete with the current kept set
on their router score; the top int(keep * n_seen) survive. All KV groups of a layer hold the same number of
entries (the budget depends only on n_seen), so the cache is a dense [B, G, n, head_dim] tensor and attention
runs on standard kernels (torch SDPA) without any custom kernel.

Prefill is chunked: each chunk attends to the compressed past plus itself (causally), then is folded into the
cache, so peak memory is bounded by the compressed cache plus one chunk.

Usage:
    cache = make_ark_cache(model, keep=0.2)
    logits = forward_chunked(model, input_ids, cache, chunk=2048)   # prefill
    model(input_ids=next_tok, cache=cache, use_cache=True)            # decode steps
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers import AttentionInterface
from transformers.cache_utils import CacheLayerMixin, DynamicCache

ATTN_IMPL = "ark_cache"


def _no_attention(*args, **kwargs):  # registered only so transformers skips building dense masks
    raise RuntimeError("ark_cache attention is implemented inside ArkAttention")


AttentionInterface.register(ATTN_IMPL, _no_attention)


class ArkKVLayer(CacheLayerMixin):
    is_sliding = False
    is_compileable = False
    is_croppable = False

    def __init__(self, keep: float, window: int = 64, n_sink: int = 4, min_budget: int = 0, slack: int = 64):
        super().__init__()
        self.keep, self.window, self.n_sink, self.min_budget, self.slack = keep, window, n_sink, min_budget, slack
        self.n_seen = 0
        self.expected = 0  # planned length (e.g. the prompt length, known before prefill)
        # Preallocated storage [B, G, cap, hd] / [B, G, cap]; the first n slots are valid. After prefill the valid
        # slots are in time order (sinks | kept | window); decode overwrites evicted slots in place, so afterwards
        # the order is arbitrary (attention over a set with RoPE already applied does not depend on it).
        self._k = self._v = self._score = self._pos = None
        self.n = 0
        self.n_sinks_stored = self.n_kept = self.n_win = 0
        self._staged = False

    # --- CacheLayerMixin API -----------------------------------------------------------------------------------
    def lazy_initialization(self, key_states, value_states):
        self.is_initialized = True

    def update(self, *args, **kwargs):
        raise RuntimeError("ArkKVLayer is filled by ArkAttention.forward_cached, not by update()")

    def get_seq_length(self) -> int:
        return self.n_seen

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self.n_seen + query_length, 0

    def get_max_length(self) -> int:
        return -1

    def reset(self):
        self.__init__(self.keep, self.window, self.n_sink, self.min_budget, self.slack)

    # --- storage ------------------------------------------------------------------------------------------------
    k = property(lambda self: None if self._k is None else self._k[:, :, :self.n])
    v = property(lambda self: None if self._v is None else self._v[:, :, :self.n])
    score = property(lambda self: None if self._score is None else self._score[:, :, :self.n])
    pos = property(lambda self: None if self._pos is None else self._pos[:, :, :self.n])

    def past(self):
        """Keys / values every new query may attend to (RoPE already applied): [B, G, n, hd] or None."""
        return (None, None) if self._k is None else (self.k, self.v)

    def entries(self) -> int:
        return self.n

    def capacity(self) -> int:
        return 0 if self._k is None else self._k.shape[2]

    def nbytes(self) -> int:
        """Bytes allocated for keys and values (capacity, not only valid slots)."""
        return 0 if self._k is None else self._k.numel() * self._k.element_size() * 2

    def _counts(self, n_seen: int):
        """Number of sink and window positions (disjoint) among n_seen tokens."""
        s = min(self.n_sink, n_seen)
        w = max(0, n_seen - max(self.n_sink, n_seen - self.window))
        return s, w

    def _budget(self) -> int:
        return max(int(self.keep * max(self.n_seen, self.expected)), self.min_budget)

    def _store(self, k, v, score, pos):
        """Replace the storage with these entries, leaving `slack` free slots for decode."""
        B, G, n, hd = k.shape
        cap = n + self.slack
        self._k = k.new_empty(B, G, cap, hd)
        self._v = v.new_empty(B, G, cap, hd)
        self._score = score.new_empty(B, G, cap)
        self._pos = pos.new_empty(B, G, cap)
        for buf, t in ((self._k, k), (self._v, v), (self._score, score), (self._pos, pos)):
            buf[:, :, :n] = t
        self.n = n

    def _grow(self):
        B, G, cap, hd = self._k.shape
        extra = max(self.slack, cap // 8)
        pad = lambda t: torch.cat([t, t.new_empty(*t.shape[:2], extra, *t.shape[3:])], 2)  # noqa: E731
        self._k, self._v, self._score, self._pos = pad(self._k), pad(self._v), pad(self._score), pad(self._pos)

    # --- prefill (chunk of C > 1 tokens, or the first token) ----------------------------------------------------
    @torch.no_grad()
    def append(self, k: torch.Tensor, v: torch.Tensor, score: torch.Tensor):
        """Fold a chunk of new tokens into the cache. k, v: [B, G, C, hd]; score: [B, G, C] router logits."""
        B, G, C, _ = k.shape
        pos = torch.arange(self.n_seen, self.n_seen + C, device=k.device).expand(B, G, C)
        score = score.float()
        if self._k is not None:
            k, v = torch.cat([self.k, k], 2), torch.cat([self.v, v], 2)
            score, pos = torch.cat([self.score, score], 2), torch.cat([self.pos, pos], 2)
        self.n_seen += C
        n = k.shape[2]
        s, w = self._counts(self.n_seen)
        budget = self._budget()
        n_cand = n - s - w
        if n_cand > budget:
            # Keep sinks and window unconditionally (+inf rank), then the top `budget` candidates by router score.
            protected = (pos < self.n_sink) | (pos >= self.n_seen - self.window)
            idx = score.masked_fill(protected, float("inf")).topk(s + w + budget, dim=-1).indices
            idx = idx.gather(2, pos.gather(2, idx).argsort(-1))  # time order
            g = lambda t: t.gather(2, idx[..., None].expand(*idx.shape, t.shape[-1]))  # noqa: E731
            k, v, score, pos = g(k), g(v), score.gather(2, idx), pos.gather(2, idx)
            n_cand = budget
        self._store(k, v, score, pos)
        self.n_sinks_stored, self.n_kept, self.n_win = s, n_cand, w

    # --- decode (one token): stage -> attend over the buffer in place -> commit ----------------------------------
    @torch.no_grad()
    def stage(self, k: torch.Tensor, v: torch.Tensor, score: torch.Tensor):
        """Write one new token into the next free slot (no copy of the cache); return the keys / values the token
        attends to (all valid entries plus itself). Call commit() after attention."""
        if self.n == self.capacity():
            self._grow()
        n = self.n
        self._k[:, :, n] = k[:, :, 0]
        self._v[:, :, n] = v[:, :, 0]
        self._score[:, :, n] = score[:, :, 0].float()
        self._pos[:, :, n] = self.n_seen
        self._staged = True
        return self._k[:, :, :n + 1], self._v[:, :, :n + 1]

    @torch.no_grad()
    def commit(self):
        """Admit the staged token. If that pushes the candidates (non-sink, non-window) over budget, evict the
        lowest-scoring candidate by moving the staged token into its slot. Equivalent to append() for C=1: the
        budget never decreases, so at most one entry is over it."""
        assert self._staged
        self._staged = False
        self.n_seen += 1
        s, w = self._counts(self.n_seen)
        n_cand = self.n + 1 - s - w
        if n_cand > self._budget():
            n = self.n
            pos, score = self._pos[:, :, :n], self._score[:, :, :n]
            cand = (pos >= self.n_sink) & (pos < self.n_seen - self.window)
            slot = score.masked_fill(~cand, float("inf")).argmin(-1, keepdim=True)  # [B, G, 1]
            for buf in (self._k, self._v):
                buf.scatter_(2, slot[..., None].expand(-1, -1, 1, buf.shape[-1]), buf[:, :, n:n + 1])
            for buf in (self._score, self._pos):
                buf.scatter_(2, slot, buf[:, :, n:n + 1])
            n_cand -= 1
        else:
            self.n += 1
        self.n_sinks_stored, self.n_kept, self.n_win = s, n_cand, w


def set_expected_length(cache: DynamicCache, n: int):
    for l in cache.layers:
        if isinstance(l, ArkKVLayer):
            l.expected = n


def make_ark_cache(model, keep: float, window: int = 64, n_sink: int = 4, min_budget: int = 0) -> DynamicCache:
    """A DynamicCache for the hybrid model whose full-attention layers are ArkKVLayers. Also switches the model's
    attention implementation name so that no dense [T, T] masks are materialised."""
    from .convert import ark_modules

    model.config._attn_implementation = ATTN_IMPL
    text_cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    text_cfg._attn_implementation = ATTN_IMPL
    cache = DynamicCache(config=model.config)
    for a in ark_modules(model):
        cache.layers[a.layer_idx] = ArkKVLayer(keep, window, n_sink, min_budget)
    return cache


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
    """Bytes actually held per kind of layer state."""
    kv = sum(l.nbytes() for l in cache.layers if isinstance(l, ArkKVLayer))
    other = sum(tensor_bytes(vars(l)) for l in cache.layers if not isinstance(l, ArkKVLayer))
    entries = [l.entries() for l in cache.layers if isinstance(l, ArkKVLayer)]
    return {"attn_kv_bytes": kv, "other_state_bytes": other, "attn_entries_per_group": entries}


@torch.no_grad()
def forward_chunked(model, input_ids: torch.Tensor, cache: DynamicCache, chunk: int = 2048,
                    logits_from: int | None = None):
    """Prefill input_ids through the cache in chunks. Returns logits for positions >= logits_from (default: last
    position only), computing the LM head only there."""
    T = input_ids.shape[1]
    logits_from = T - 1 if logits_from is None else logits_from
    outs = []
    for s in range(0, T, chunk):
        e = min(T, s + chunk)
        h = model.model(input_ids=input_ids[:, s:e], cache=cache, use_cache=True).last_hidden_state
        if e > logits_from:
            outs.append(model.lm_head(h[:, max(0, logits_from - s):]))
    return torch.cat(outs, 1)


def attend(q, k_past, v_past, k_new, v_new, scaling: float):
    """q: [B, H, C, hd]; past [B, G, P, hd] (all visible); new [B, G, C, hd] (causal). Returns [B, H, C, hd]."""
    C = q.shape[2]
    k = k_new if k_past is None else torch.cat([k_past, k_new], 2)
    v = v_new if v_past is None else torch.cat([v_past, v_new], 2)
    P = k.shape[2] - C
    mask = None
    if C > 1:
        mask = torch.ones(C, P + C, dtype=torch.bool, device=q.device)
        mask[:, P:] = torch.tril(mask[:, P:])
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scaling, enable_gqa=True)
