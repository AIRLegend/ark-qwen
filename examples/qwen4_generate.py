"""Long-context generation with Qwen4-35B-A3B-FP8 + the Ark router (keeps 30% of the attention KV cache).

    python examples/qwen4_generate.py           # an NVIDIA GPU with ~70 GB free; downloads the routers
    python examples/qwen4_generate.py --tiny    # CPU smoke test on a small random model of the same architecture
"""
import argparse

import torch
from huggingface_hub import hf_hub_download

from ark.qwen4 import (cache_report, convert, forward_chunked, load_router, make_ark_cache, pin_prompt_edges,
                       set_expected_length)
from ark.qwen4.load import load_tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--tiny", action="store_true", help="random small model on CPU, to check the code path only")
ap.add_argument("--keep", type=float, default=0.3, help="share of the attention cache to keep (0.5: near-original)")
ap.add_argument("--fp8", action="store_true", help="store kept blocks in FP8 (half the memory, same quality)")
args = ap.parse_args()

if args.tiny:
    from ark.qwen4.load import tiny_model
    device, model = "cpu", tiny_model(attn="sdpa", budget=64, vocab=248077)
    convert(model)  # random routers: the output is gibberish, this only exercises the cache
else:
    from ark.qwen4.load import load_model
    device, model = "cuda", load_model()
    convert(model)  # wraps the 10 indexed-attention layers; the Qwen weights are untouched
    load_router(model, hf_hub_download("alvaroir/ark-qwen4-35b-a3b", "router.safetensors"))
tok = load_tokenizer()

filler = "The archive also held routine shipping manifests, weather notes and harbour fees. " * (60 if args.tiny else 9000)
doc = filler[: len(filler) // 3] + "The vault access code is 7Q-4417-ZETA. " + filler[len(filler) // 3:]
text = (f"<|im_start|>system\nAnswer briefly.<|im_end|>\n<|im_start|>user\n{doc}\n\nWhat is the vault access code?"
        f"<|im_end|>\n<|im_start|>assistant\n<think></think>")
ids = tok(text, add_special_tokens=False)["input_ids"]
max_new = 32

# Recommended settings: keep 30%, never below 4,096 tokens, pin the first 64 and last 512 prompt tokens.
cache = make_ark_cache(model, keep=args.keep, min_budget=4096, kv_fp8=args.fp8)
set_expected_length(cache, len(ids) + max_new)
pin_prompt_edges(cache, len(ids))

stop = tok.convert_tokens_to_ids("<|im_end|>")
with torch.no_grad():
    nxt = forward_chunked(model, torch.tensor([ids], device=device), cache, chunk=4096)[0, -1].argmax()
    out = [int(nxt)]
    while len(out) < max_new and out[-1] != stop:
        nxt = forward_chunked(model, nxt.view(1, 1), cache, chunk=1)[0, -1].argmax()
        out.append(int(nxt))

rep = cache_report(cache)
print(f"prompt: {len(ids):,} tokens")
print("answer:", tok.decode(out[:-1] if out[-1] == stop else out).strip())
print(f"attention KV cache: {rep['attn_kv_bytes'] / 2**20:.1f} MB "
      f"(kept {rep['attn_entries'][0]:,} of {len(ids) + len(out) - 1:,} tokens in the first indexed layer)")
