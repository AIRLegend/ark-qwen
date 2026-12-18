"""Ark attention as a drop-in replacement for Qwen3.5's full-attention layers.

The readout is computed as ONE softmax over modified logits:

    logit[t, j] = q_t.k_j * scale                                        if r_j = 1  (Qwen's attention, RoPE)
    logit[t, j] = log(phi(q~_t).phi(k~_j)) + (L_t - L_j) + b_lin[h]       if r_j = 0  (new linear branch)

where L is the cumulative log decay. softmax(logit) @ V is exactly Ark's shared-normaliser readout
(paper Eq. 4/5); tests/test_readout.py checks it against an explicit recurrent implementation.

With every entry retained (policy "all_kv") the module reproduces the original Qwen attention exactly.
This is the training / evaluation reference: dense, O(T^2), chunked over queries to bound memory. Inference with a
real compressed cache goes through forward_cached (ark/qwen35/cache.py), which keeps only the token selection.

Routing policies (set with convert.set_policy): learned (router threshold), learned_topk (exact keep*T budget),
all_kv (the original model), all_linear, random, streaming (StreamingLLM) and snapkv (query-aware reference).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

POLICIES = ("learned", "learned_topk", "all_kv", "all_linear", "random", "streaming", "snapkv")


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def phi(x: torch.Tensor) -> torch.Tensor:
    """1 + elu feature map: strictly positive."""
    return 1.0 + F.elu(x)


class ArkAttention(nn.Module):
    """Wraps a `Qwen3_5Attention` (kept as `self.base`, weights untouched) and adds the Ark parameters."""

    def __init__(
        self,
        base: nn.Module,
        hidden_size: int,
        lora_rank: int = 64,
        tau: float = 0.5,
        init_decay: float = 0.999,
        router_init_std: float = 0.02,
        query_chunk: int = 1024,
    ):
        super().__init__()
        self.base = base
        cfg = base.config
        self.layer_idx = base.layer_idx
        self.head_dim = base.head_dim
        self.n_heads = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.n_rep = self.n_heads // self.n_kv
        self.scaling = base.scaling
        self.tau = tau
        self.query_chunk = query_chunk
        d, hd = hidden_size, self.head_dim

        # Router: one score per (token, KV group). Bias is calibrated later to hit the target retention.
        self.router = nn.Linear(d, self.n_kv)
        nn.init.normal_(self.router.weight, std=router_init_std)
        nn.init.zeros_(self.router.bias)

        # Scalar data-dependent decay per KV group (linear branch only), initialised near init_decay.
        self.decay = nn.Linear(d, self.n_kv)
        nn.init.normal_(self.decay.weight, std=1e-3)
        nn.init.constant_(self.decay.bias, math.log(init_decay / (1 - init_decay)))

        # Linear-branch LoRA on the (pre-norm, pre-RoPE) query/key projections. B = 0 at init.
        self.q_lora_A = nn.Linear(d, lora_rank, bias=False)
        self.q_lora_B = nn.Linear(lora_rank, self.n_heads * hd, bias=False)
        self.k_lora_A = nn.Linear(d, lora_rank, bias=False)
        self.k_lora_B = nn.Linear(lora_rank, self.n_kv * hd, bias=False)
        for A, B in ((self.q_lora_A, self.q_lora_B), (self.k_lora_A, self.k_lora_B)):
            nn.init.normal_(A.weight, std=1.0 / math.sqrt(d))
            nn.init.zeros_(B.weight)
        self.q_lin_norm = RMSNorm(hd)
        self.k_lin_norm = RMSNorm(hd)
        # Per-query-head log-mass offset of the linear branch (absorbs the 1/sqrt(d) scale and more).
        self.lin_bias = nn.Parameter(torch.full((self.n_heads,), -math.log(hd)))

        # Runtime switches (not parameters).
        self.policy = "learned"
        self.linear_branch = True  # False = pure eviction: non-retained entries are dropped
        self.policy_kwargs: dict = {}  # keep_frac, n_sink, seed
        self.compute_router_loss = False
        self.n_router_queries = 10
        self.record_router_logits = False
        self.extra_query_positions: torch.Tensor | None = None  # [B, m] extra router-loss queries
        self.visible_mask: torch.Tensor | None = None  # [B, G, T, T] explicit visible sets (tests of the real cache)
        self.calibrate_mass = False  # set by convert.calibrate_linear_mass
        self.stash: dict = {}
        self._window, self._n_sink, self._prefill = 0, 0, 0  # set by route() from policy_kwargs

    def ark_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith("base.")]

    # ------------------------------------------------------------------ projections
    def project(self, x: torch.Tensor, position_embeddings) -> dict:
        base, hd = self.base, self.head_dim
        B, T, _ = x.shape
        q_full, gate = torch.chunk(base.q_proj(x).view(B, T, -1, hd * 2), 2, dim=-1)
        gate = gate.reshape(B, T, -1)
        k_raw = base.k_proj(x).view(B, T, self.n_kv, hd)
        v = base.v_proj(x).view(B, T, self.n_kv, hd).transpose(1, 2)

        q = base.q_norm(q_full).transpose(1, 2)
        k = base.k_norm(k_raw).transpose(1, 2)
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        out = {"q": q, "k": k, "v": v, "gate": gate}
        if self.policy == "all_kv":
            return out

        xf = x.float()
        q_lin = q_full.float() + self.q_lora_B(self.q_lora_A(xf)).view(B, T, self.n_heads, hd)
        k_lin = k_raw.float() + self.k_lora_B(self.k_lora_A(xf)).view(B, T, self.n_kv, hd)
        out["phi_q"] = phi(self.q_lin_norm(q_lin)).transpose(1, 2)  # [B, H, T, hd]
        out["phi_k"] = phi(self.k_lin_norm(k_lin)).transpose(1, 2)  # [B, G, T, hd]
        out["L"] = F.logsigmoid(self.decay(xf)).transpose(1, 2).cumsum(-1)  # [B, G, T]
        if self.policy in ("learned", "learned_topk") or self.record_router_logits:
            # Detached input: router losses must not reach earlier layers (paper Sec. 3.2).
            logits = self.router(xf.detach()).transpose(1, 2)  # [B, G, T]
            out["router_logits"] = logits
            out["r_soft"] = torch.sigmoid(logits)
        return out

    # ------------------------------------------------------------------ routing
    def route(self, p: dict, B: int, T: int, device) -> torch.Tensor | None:
        """Per-entry routing [B, G, T] (True = KV cache), or None for policies defined per (t, j)."""
        kw = self.policy_kwargs
        if self.policy == "all_kv":
            r = torch.ones(B, self.n_kv, T, dtype=torch.bool, device=device)
        elif self.policy == "all_linear":
            r = torch.zeros(B, self.n_kv, T, dtype=torch.bool, device=device)
        elif self.policy == "learned":
            r = (p["r_soft"] > self.tau).detach()
        elif self.policy == "learned_topk":
            # Exact budget: per sequence and KV group keep the keep_frac*T highest router scores. Each score
            # depends only on its own token; the per-sequence cutoff is what makes memory exactly matched.
            k = max(1, int(kw["keep_frac"] * T))
            idx = p["r_soft"].detach().topk(k, dim=-1).indices
            r = torch.zeros(B, self.n_kv, T, dtype=torch.bool, device=device).scatter_(-1, idx, True)
        elif self.policy == "random":
            g = torch.Generator(device="cpu").manual_seed(kw.get("seed", 0) * 1000 + self.layer_idx)
            r = (torch.rand(B, self.n_kv, T, generator=g) < kw["keep_frac"]).to(device)
        elif self.policy == "streaming":
            # No per-entry retention: only sinks + a recent window (window defaults to keep_frac * T).
            r = torch.zeros(B, self.n_kv, T, dtype=torch.bool, device=device)
            self._window = kw.get("window") or max(1, int(kw["keep_frac"] * T))
            self._n_sink = kw.get("n_sink", 4)
        elif self.policy == "snapkv":
            r = self.snapkv_select(p, B, T, device)
        else:
            raise ValueError(f"unknown policy {self.policy!r}")
        # SnapKV-style evaluation: the prompt (first prefill_len tokens) is processed with full attention and
        # compression applies to the tokens generated after it.
        self._prefill = kw.get("prefill_len", 0) if self.policy == "snapkv" else 0
        if self.policy != "streaming":
            self._window, self._n_sink = kw.get("window", 0), kw.get("n_sink", 0)
        return r

    @torch.no_grad()
    def snapkv_select(self, p: dict, B: int, T: int, device) -> torch.Tensor:
        """SnapKV (Li et al., 2024): score prompt keys by the attention they get from the last `obs_window`
        prompt queries (averaged over the query heads of each KV group, max-pooled with kernel 7), keep the
        top ones plus the observation window. Budget = kw["budget"] entries out of the prompt."""
        kw = self.policy_kwargs
        P, obs = kw["prefill_len"], kw.get("obs_window", 32)
        budget = int(kw["budget"])
        r = torch.zeros(B, self.n_kv, T, dtype=torch.bool, device=device)
        r[:, :, P - obs:] = True  # observation window + everything after the prompt
        n_pick = min(max(budget - obs, 0), P - obs)
        if n_pick <= 0:
            return r
        G, R, hd = self.n_kv, self.n_rep, self.head_dim
        q = p["q"][:, :, P - obs:P].float().reshape(B, G, R, obs, hd)
        logits = torch.einsum("bgrnd,bgjd->bgrnj", q, p["k"][:, :, :P].float()) * self.scaling
        t = torch.arange(P - obs, P, device=device)[:, None]
        logits = logits.masked_fill(torch.arange(P, device=device)[None, :] > t, float("-inf"))
        score = torch.softmax(logits, -1).mean(dim=(2, 3))[:, :, : P - obs]  # [B, G, P-obs]
        score = F.max_pool1d(score, kernel_size=7, stride=1, padding=3)
        idx = score.topk(n_pick, dim=-1).indices
        r.scatter_(2, idx, True)
        return r

    def local_mask(self, s: int, e: int, device) -> torch.Tensor | None:
        """Fixed-size exact memory: attention sinks (first n_sink tokens) + the last `window` tokens. [C, e]"""
        if not (self._window or self._n_sink):
            return None
        t = torch.arange(s, e, device=device)[:, None]
        j = torch.arange(e, device=device)[None, :]
        return (j < self._n_sink) | (t - j < self._window)

    def keep_mask(self, r: torch.Tensor, s: int, e: int, device) -> torch.Tensor:
        """Boolean keep mask broadcastable to [B, G, rep, e-s, e] for query rows s..e-1."""
        keep = r[:, :, None, None, :e]
        local = self.local_mask(s, e, device)
        if local is not None:
            keep = keep | local[None, None, None]
        if self._prefill:
            keep = keep | (torch.arange(s, e, device=device) < self._prefill)[None, None, None, :, None]
        return keep

    # ------------------------------------------------------------------ readout
    def logits_block(self, p: dict, r, s: int, e: int) -> torch.Tensor:
        """Modified logits for query rows s..e-1 against keys 0..e-1: [B, G, rep, e-s, e] (fp32)."""
        B, G, R = p["q"].shape[0], self.n_kv, self.n_rep
        hd = self.head_dim
        q = p["q"][:, :, s:e].float().reshape(B, G, R, e - s, hd)
        k = p["k"][:, :, :e].float()
        exp_logits = torch.einsum("bgrcd,bgjd->bgrcj", q, k) * self.scaling

        device = exp_logits.device
        t_idx = torch.arange(s, e, device=device)[:, None]
        j_idx = torch.arange(e, device=device)[None, :]
        causal = j_idx <= t_idx  # [C, e]

        vis = self.visible_mask
        if vis is not None:
            logits = exp_logits.masked_fill(~vis[:, :, None, s:e, :e], float("-inf"))
        elif self.policy == "all_kv":
            logits = exp_logits
        else:
            keep = self.keep_mask(r, s, e, device)
            if self.linear_branch:
                lin = self.linear_logits(p, s, e)
                logits = torch.where(keep, exp_logits, lin)
            else:
                # Pure eviction: drop non-retained entries; the current token itself always stays visible.
                keep = keep | (j_idx == t_idx)
                logits = exp_logits.masked_fill(~keep, float("-inf"))
        return logits.masked_fill(~causal, float("-inf"))

    def linear_logits(self, p: dict, s: int, e: int) -> torch.Tensor:
        B, G, R, hd = p["q"].shape[0], self.n_kv, self.n_rep, self.head_dim
        pq = p["phi_q"][:, :, s:e].reshape(B, G, R, e - s, hd)
        pk = p["phi_k"][:, :, :e]
        sim = torch.einsum("bgrcd,bgjd->bgrcj", pq, pk).clamp_min(1e-30)
        L = p["L"]
        decay = L[:, :, s:e, None] - L[:, :, None, :e]  # [B, G, C, e]
        bias = self.lin_bias.view(1, G, R, 1, 1)
        return sim.log() + decay[:, :, None] + bias

    def readout(self, p: dict, r) -> torch.Tensor:
        B, _, T, hd = p["q"].shape
        v = p["v"].float()
        outs = []
        for s in range(0, T, self.query_chunk):
            e = min(T, s + self.query_chunk)
            probs = torch.softmax(self.logits_block(p, r, s, e), dim=-1)
            outs.append(torch.einsum("bgrcj,bgjd->bgrcd", probs, v[:, :, :e]))
        out = torch.cat(outs, dim=3)  # [B, G, R, T, hd]
        return out.reshape(B, self.n_heads, T, hd)

    # ------------------------------------------------------------------ router loss
    def router_approx_loss(self, p: dict) -> torch.Tensor:
        """KL(P_exp || P~) on sampled queries; gradients reach the router scores only (paper Eq. 8).

        Queries: n_router_queries uniform positions per sequence, plus `self.extra_query_positions`
        ([B, m] long tensor, e.g. answer positions of synthetic retrieval sequences) when set."""
        B, H, T, hd = p["q"].shape
        G, R = self.n_kv, self.n_rep
        dev = p["q"].device
        t = torch.randint(0, T, (B, self.n_router_queries), device=dev)
        if self.extra_query_positions is not None:
            t = torch.cat([t, self.extra_query_positions.to(dev)], dim=1)
        bi = torch.arange(B, device=dev)[:, None]
        j = torch.arange(T, device=dev)
        with torch.no_grad():
            # Gather the query rows per sequence: [B, G, R, n, hd]
            q = p["q"].float().reshape(B, G, R, T, hd).permute(0, 3, 1, 2, 4)[bi, t].permute(0, 2, 3, 1, 4)
            pq = p["phi_q"].reshape(B, G, R, T, hd).permute(0, 3, 1, 2, 4)[bi, t].permute(0, 2, 3, 1, 4)
            exp_logits = torch.einsum("bgrnd,bgjd->bgrnj", q, p["k"].float()) * self.scaling
            sim = torch.einsum("bgrnd,bgjd->bgrnj", pq, p["phi_k"]).clamp_min(1e-30)
            L = p["L"]  # [B, G, T]
            Lt = L.permute(0, 2, 1)[bi, t].permute(0, 2, 1)  # [B, G, n]
            lin_logits = sim.log() + (Lt[..., None] - L[:, :, None, :])[:, :, None]
            causal = (j[None, None, :] <= t[:, :, None])[:, None, None]  # [B, 1, 1, n, T]
            P_exp = torch.softmax(exp_logits.masked_fill(~causal, float("-inf")), -1)
            P_lin = torch.softmax(lin_logits.masked_fill(~causal, float("-inf")), -1)
        r = p["r_soft"][:, :, None, None, :]  # [B, G, 1, 1, T]
        if self._window or self._n_sink:
            # Entries inside the fixed local memory are always exact: the router is not asked about them.
            local = (j[None, None, :] < self._n_sink) | (t[:, :, None] - j[None, None, :] < self._window)  # [B, n, T]
            r = torch.where(local[:, None, None], torch.ones_like(r), r)
        mix = r * P_exp + (1 - r) * P_lin
        P_tilde = mix / mix.sum(-1, keepdim=True).clamp_min(1e-30)
        kl = (P_exp * (P_exp.clamp_min(1e-30).log() - P_tilde.clamp_min(1e-30).log())).sum(-1)
        return kl.mean()

    # ------------------------------------------------------------------ calibration
    @torch.no_grad()
    def linear_mass_offset(self, p: dict, r: torch.Tensor, n: int = 64) -> torch.Tensor:
        """Per-head log-ratio between the teacher's softmax mass on entries the linear branch will hold and the
        linear branch's (bias-free) mass on them. Setting lin_bias to this makes the linear branch carry the
        right total weight from the start. Returns [H] (nan where undefined)."""
        B, H, T, hd = p["q"].shape
        G, R = self.n_kv, self.n_rep
        t = torch.linspace(T // 4, T - 1, n, device=p["q"].device).long()
        q = p["q"].float().reshape(B, G, R, T, hd)[:, :, :, t]
        exp_logits = torch.einsum("bgrnd,bgjd->bgrnj", q, p["k"].float()) * self.scaling
        pq = p["phi_q"].reshape(B, G, R, T, hd)[:, :, :, t]
        sim = torch.einsum("bgrnd,bgjd->bgrnj", pq, p["phi_k"]).clamp_min(1e-30)
        L = p["L"]
        lin_logits = sim.log() + (L[:, :, t, None] - L[:, :, None, :])[:, :, None]
        j = torch.arange(T, device=t.device)[None, :]
        causal = j <= t[:, None]
        local = (j < self._n_sink) | (t[:, None] - j < self._window)
        held = causal & ~local & ~r[:, :, None, None, :]  # [B, G, 1, n, T]
        lse = lambda x: torch.logsumexp(x.masked_fill(~held, float("-inf")), -1)  # noqa: E731
        diff = lse(exp_logits) - lse(lin_logits)  # [B, G, R, n]
        diff = torch.where(torch.isfinite(diff), diff, torch.nan)
        return diff.nanmean(dim=(0, 3)).reshape(H)

    # ------------------------------------------------------------------ forward
    def forward_cached(self, x, position_embeddings, layer):
        """Inference with the real compressed cache (ark.qwen35.cache.ArkKVLayer): attend to the cached sinks + kept +
        window entries and, causally, to this chunk; then fold the chunk into the cache."""
        from .cache import attend

        base, hd = self.base, self.head_dim
        B, T, _ = x.shape
        q_full, gate = torch.chunk(base.q_proj(x).view(B, T, -1, hd * 2), 2, dim=-1)
        k = base.k_norm(base.k_proj(x).view(B, T, self.n_kv, hd)).transpose(1, 2)
        v = base.v_proj(x).view(B, T, self.n_kv, hd).transpose(1, 2)
        q = base.q_norm(q_full).transpose(1, 2)
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        self.stash = {}
        score = self.router(x.float()).transpose(1, 2)  # [B, G, T] logits (ranking only)
        if T == 1 and layer.entries() > 0:  # decode: attend over the preallocated buffer in place
            kk, vv = layer.stage(k, v, score)
            out = F.scaled_dot_product_attention(q, kk, vv, scale=self.scaling, enable_gqa=True)
            layer.commit()
        else:
            k_past, v_past = layer.past()
            out = attend(q, k_past, v_past, k, v, self.scaling)  # [B, H, T, hd]
            layer.append(k, v, score)
        out = out.transpose(1, 2).reshape(B, T, -1) * torch.sigmoid(gate.reshape(B, T, -1))
        return self.base.o_proj(out), None

    def forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
        if cache is not None:
            from .cache import ArkKVLayer

            layer = cache.layers[self.layer_idx]
            if not isinstance(layer, ArkKVLayer):
                raise NotImplementedError("use ark.qwen35.cache.make_ark_cache(model, keep) as the cache")
            return self.forward_cached(hidden_states, position_embeddings, layer)
        x = hidden_states
        B, T, _ = x.shape
        p = self.project(x, position_embeddings)
        r = self.route(p, B, T, x.device)

        self.stash = {}
        if "r_soft" in p:
            self.stash["r_soft"] = p["r_soft"]
            self.stash["router_logits"] = p["router_logits"]
        if r is not None:
            self.stash["route"] = r
        if self.calibrate_mass:
            self.stash["mass_offset"] = self.linear_mass_offset(p, r)
        if self.compute_router_loss and self.policy == "learned":
            self.stash["approx_loss"] = self.router_approx_loss(p)

        out = self.readout(p, r)  # [B, H, T, hd] fp32
        out = out.transpose(1, 2).reshape(B, T, -1).to(x.dtype)
        out = out * torch.sigmoid(p["gate"])
        return self.base.o_proj(out), None
