"""Real memory and decode speed: original Qwen3.5 (standard DynamicCache, SDPA) vs the Ark compressed cache.

Both run the same protocol: chunked prefill of a `length`-token context (chunk 2048), then `n_decode` greedy decode
steps. Reported per setting:
  cache_MB       : bytes actually held by the cache after prefill (attention KV + DeltaNet states)
  attn_kv_MB     : the attention-layer KV part of it
  peak_MB        : peak allocated GPU memory during prefill + decode, minus the weights (CUDA only)
  decode_tok_s   : decode throughput (batch * steps / time)

  python -m ark.qwen35.bench --ark runs/router_ft/ark.pt --keep 0.2 --lengths 8192,16384,32768,65536 \
      --batches 1,8 --out runs/bench_memory
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
from transformers.cache_utils import DynamicCache

from ark.qwen35.cache import cache_report, forward_chunked, make_ark_cache, tensor_bytes
from ark.qwen35.convert import convert_to_ark, load_ark_state_dict, load_qwen
from ark.qwen35.data import ensure_dir, pick_device


def state_bytes(cache) -> tuple[int, int]:
    """(attention KV bytes, total bytes) held by any cache."""
    if any(type(l).__name__ == "ArkKVLayer" for l in cache.layers):
        r = cache_report(cache)
        return r["attn_kv_bytes"], r["attn_kv_bytes"] + r["other_state_bytes"]
    kv = sum(tensor_bytes([l.keys, l.values]) for l in cache.layers if getattr(l, "keys", None) is not None)
    return kv, sum(tensor_bytes(vars(l)) for l in cache.layers)


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def run(model, make_cache, ids, n_decode, chunk, device):
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
    cache = make_cache()
    sync(device)
    t0 = time.time()
    logits = forward_chunked(model, ids, cache, chunk=chunk)
    sync(device)
    t_prefill = time.time() - t0
    kv, tot = state_bytes(cache)
    tok = logits[:, -1].argmax(-1, keepdim=True)
    t0 = time.time()
    for _ in range(n_decode):
        tok = forward_chunked(model, tok, cache, chunk=1)[:, -1].argmax(-1, keepdim=True)
    sync(device)
    t_dec = time.time() - t0
    res = {"cache_MB": tot / 2**20, "attn_kv_MB": kv / 2**20, "prefill_s": t_prefill,
           "decode_tok_s": ids.shape[0] * n_decode / t_dec}
    if device == "cuda":
        res["peak_MB"] = (torch.cuda.max_memory_allocated() - base) / 2**20
    del cache
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B-Base")
    ap.add_argument("--ark", required=True)
    ap.add_argument("--keep", type=float, default=0.2)
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--n_sink", type=int, default=4)
    ap.add_argument("--lengths", default="8192,16384,32768,65536")
    ap.add_argument("--batches", default="1")
    ap.add_argument("--n_decode", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="runs/bench_memory")
    args = ap.parse_args()
    device = pick_device(args.device)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    ensure_dir(args.out)

    orig, _ = load_qwen(args.model, dtype=dtype, device=device)
    orig.config._attn_implementation = "sdpa"
    orig.config.get_text_config()._attn_implementation = "sdpa"
    ark, _ = load_qwen(args.model, dtype=dtype, device=device)
    convert_to_ark(ark)
    load_ark_state_dict(ark, torch.load(args.ark, map_location="cpu"))
    ark.eval()

    rng = np.random.default_rng(0)
    rows = []
    for B in [int(b) for b in args.batches.split(",")]:
        for L in [int(x) for x in args.lengths.split(",")]:
            ids = torch.from_numpy(rng.integers(1000, 100000, size=(B, L))).to(device)
            for name, model, mk in (
                ("original", orig, lambda: DynamicCache(config=orig.config)),
                (f"ark_keep{args.keep}", ark, lambda: make_ark_cache(ark, args.keep, args.window, args.n_sink)),
            ):
                try:
                    r = run(model, mk, ids, args.n_decode, args.chunk, device)
                except torch.OutOfMemoryError:
                    r = {"oom": True}
                    torch.cuda.empty_cache()
                r = {"method": name, "batch": B, "length": L, **{k: round(v, 2) if isinstance(v, float) else v
                                                                  for k, v in r.items()}}
                rows.append(r)
                print(r, flush=True)
                json.dump(rows, open(os.path.join(args.out, "bench.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
