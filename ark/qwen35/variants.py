"""Model variants compared at matched KV memory.

Every compressed variant holds the same number of KV entries per group: keep*T + window + n_sink
(T = sequence length, or the prompt length for prompt-based tasks). Ark-style variants additionally carry the
fixed linear state (0.79M values); memory.py reports both.
"""

from __future__ import annotations

from ark.qwen35.convert import set_policy

VARIANTS = {
    # name: description
    "original": "Qwen3.5-0.8B-Base, full KV cache",
    "ark": "learned router + window/sinks + linear state",
    "ark_topk": "learned router scores, exact per-sequence budget (top keep*T) + window/sinks + linear state",
    "ark_topk_evict": "learned router scores, exact budget + window/sinks, non-kept dropped (no linear state)",
    "cache": "REAL compressed KV cache: streaming top-k by router score + window/sinks, chunked prefill",
    "ark_evict": "learned router + window/sinks, non-retained dropped (no linear state)",
    "random_ark": "random keep + window/sinks + linear state",
    "local_linear": "window/sinks + linear state only (smaller memory)",
    "streaming": "StreamingLLM: sinks + recent window of the same total size",
    "snapkv": "SnapKV: full prefill, keep top prompt keys of the same total size",
}
NEEDS_ARK = {"cache", "ark", "ark_topk", "ark_topk_evict", "ark_evict", "random_ark", "local_linear"}
PROMPT_ONLY = {"snapkv"}  # needs a prompt/answer split: not used for perplexity


def apply_variant(model, name: str, T: int, keep: float, window: int, n_sink: int, prefill_len: int | None = None):
    local = {"window": window, "n_sink": n_sink}
    entries = int(keep * T) + window + n_sink
    if name == "original":
        set_policy(model, "all_kv")
    elif name == "ark":
        set_policy(model, "learned", linear_branch=True, **local)
    elif name == "ark_topk":
        set_policy(model, "learned_topk", linear_branch=True, keep_frac=keep, **local)
    elif name == "ark_topk_evict":
        set_policy(model, "learned_topk", linear_branch=False, keep_frac=keep, **local)
    elif name == "ark_evict":
        set_policy(model, "learned", linear_branch=False, **local)
    elif name == "random_ark":
        set_policy(model, "random", linear_branch=True, keep_frac=keep, seed=0, **local)
    elif name == "local_linear":
        set_policy(model, "streaming", linear_branch=True, **local)
    elif name == "streaming":
        set_policy(model, "streaming", linear_branch=False, window=entries - 4, n_sink=4)
    elif name == "snapkv":
        assert prefill_len is not None, "snapkv needs the prompt length"
        P = prefill_len
        set_policy(model, "snapkv", linear_branch=False, prefill_len=P,
                   budget=int(keep * P) + window + n_sink, obs_window=32)
    else:
        raise ValueError(name)
