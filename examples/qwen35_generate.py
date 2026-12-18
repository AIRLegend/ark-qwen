"""Generate with Qwen3.5-0.8B-Base + the Ark router compressed KV cache (keep 30% of the attention KV).

    python examples/qwen35_generate.py      # GPU, Apple silicon or CPU; downloads the routers from Hugging Face
"""
import torch
from huggingface_hub import hf_hub_download

from ark.qwen35.cache import cache_report, forward_chunked, make_ark_cache, set_expected_length
from ark.qwen35.convert import convert_to_ark, load_ark_state_dict, load_qwen

device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
dtype = torch.bfloat16 if device == "cuda" else torch.float32
model, tok = load_qwen("Qwen/Qwen3.5-0.8B-Base", dtype=dtype, device=device)
convert_to_ark(model)  # wraps the 6 full-attention layers; base weights are untouched
load_ark_state_dict(model, torch.load(hf_hub_download("alvaroir/ark-qwen3.5-0.8b", "ark.pt"), map_location="cpu"))

prompt = ("The lighthouse keeper's log noted that the supply ship code was 7Q-4417-ZETA. "
          + "The rest of the season passed quietly. " * 300
          + "\nQuestion: what was the supply ship code? Answer: The supply ship code was")
ids = tok(prompt, return_tensors="pt").input_ids.to(device)

cache = make_ark_cache(model, keep=0.3, min_budget=512)  # sinks 4 + window 64 + router top-30% of the rest
set_expected_length(cache, ids.shape[1])                 # reserve the budget of the full prompt
with torch.no_grad():
    logits = forward_chunked(model, ids, cache, chunk=2048)  # chunked prefill
    out = []
    for _ in range(12):                                       # greedy decode, in-place cache updates
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        out.append(nxt.item())
        logits = forward_chunked(model, nxt, cache, chunk=1)
print(repr(tok.decode(out)))
rep = cache_report(cache)
print(f"prompt {ids.shape[1]} tokens; attention KV entries per layer/group: {rep['attn_entries_per_group'][0]}; "
      f"attention KV {rep['attn_kv_bytes'] / 2**20:.1f} MB")
