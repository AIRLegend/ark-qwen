# Ark router for Qwen3.5-0.8B-Base: results

*December 2026 · RTX 4090s on RunPod · about $9 in total*

Two parts. **Part 2** (first below) is the released checkpoint
([alvaroir/ark-qwen3.5-0.8b](https://huggingface.co/alvaroir/ark-qwen3.5-0.8b)): a real compressed KV cache with
the router only. **Part 1** is the first, paper-faithful version, whose memory savings were computed rather than
measured; its finding that the linear branch adds nothing is why Part 2 drops it.

## Part 2: the real compressed cache (released checkpoint)

`ark/qwen35/cache.py` keeps, per full-attention layer and KV group, 4 sink tokens, the router's top
`max(keep × prompt length, 512)` tokens and the last 64; everything else is deleted. Decoding writes each new token
into a preallocated slot in place of an evicted one. With nothing evicted it reproduces the original model's logits
exactly (tests/test_cache.py). The routers were fine-tuned alone (`ark/qwen35/train_router.py`, 2,000 steps of
4 × 2,048 tokens: 40% synthetic entity pages, 20% synthetic needles, 40% FineWeb-Edu) starting from the Part 1
stage-2 checkpoint. All numbers at keep 30%, bf16, RTX 4090.

### Memory and speed (64K-token prompt)

| | Original (transformers `DynamicCache`) | Ark cache, 30% kept | Ratio |
|---|---|---|---|
| Cache, batch 1 | 787 MB | 251 MB | 3.1× less |
| Peak memory above weights, batch 1 | 1,739 MB | 545 MB | 3.2× less |
| Cache, batch 8 | 6,295 MB | 2,006 MB | 3.1× less |
| Peak memory above weights, batch 8 | 13,019 MB | 3,156 MB | 4.1× less |
| Decode, batch 8 | 276 tok/s | 259 tok/s | 94% |
| Decode, batch 1 | 34.9 tok/s | 33.4 tok/s | 96% |
| Prefill, batch 8 (chunks of 2,048) | 24.3 s | 14.8 s | 1.6× faster |

"Cache" includes the fixed-size state of the 18 Gated DeltaNet layers, which this method doesn't compress, so the
ratio is below what the attention layers alone get.

### Needle in a haystack (16 prompts per cell; original / keep 0.2 / keep 0.3, same prompts)

| | 8K | 16K | 32K | 64K |
|---|---|---|---|---|
| Single needle in an essay | 100 / 100 / 100 | 100 / 94 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| Single needle in repeated filler | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| Multi-key (4 needles, ask one) | 88 / 81 / 81 | 100 / 88 / 94 | 88 / 75 / 75 | 81 / 69 / 69 |
| UUID needle | 94 / 75 / 100 | 100 / 81 / 100 | 94 / 75 / 81 | 100 / 81 / 100 |
| **Mean** | 95.3 / 89.0 / 95.3 | 100 / 90.6 / 98.5 | 95.3 / 87.5 / 89.0 | 95.3 / 87.5 / 92.2 |

Overall: original 96.5, keep 0.3 93.8, keep 0.2 88.7. Of the 256 prompts, the original solves 8 that keep 0.3
misses (nearly all multi-key at 32K–64K) and keep 0.3 solves 1 that the original misses. One cell carries about
±10 points of noise.

## Part 1: the paper-faithful version (two memories, simulated eviction)

### Summary

We added Ark-style token routing (arXiv 2612.06276) to the 6 full-attention layers of a **frozen**
Qwen3.5-0.8B-Base. A small add-on (~1.8M parameters, 0.24% of the model, 7 MB) decides, per token, whether it
stays in the exact KV cache or is folded into a fixed-size linear state. With **10% of the KV cache kept**
(plus a 64-token window and 4 sink tokens):

- Ark **beats StreamingLLM by 4–7× on needle retrieval and ~2–3× on real-document recall** at identical memory,
  at every budget tested (5%, 10%, 20%). Quality rises smoothly with the budget.
- End-to-end distillation (stage 2) adds **+5 to +16 points on needles and +3 to +8 on recall**, for +2% perplexity.
- **SnapKV**, which selects tokens *after reading the question*, is still far ahead on real-document recall.
- The **synthetic retrieval data** used in training explains most of the needle gains but none of the
  real-document recall gains.
- The **linear state contributes almost nothing** so far: what works is the learned choice of *which* tokens to keep.

Memory per sequence in the attention layers (10% kept): **4.9× smaller at 8K, 7.8× at 32K, 9.3× at 128K**
(arithmetic from cache sizes). Speed was not measured: the reference implementation masks a dense attention
matrix, so it is slower than the original, not faster.

Total compute cost: **$6.02** (two RTX 4090 pods on RunPod, ~6.7 GPU-hours).

---

### Setup

| | |
|---|---|
| Base model | Qwen3.5-0.8B-Base (24 layers; full attention at layers 3, 7, 11, 15, 19, 23; the rest Gated DeltaNet) |
| What is trained | Router (one per layer and KV group), LoRA-64 q/k projections for the linear branch, scalar decay, norms, mass offsets. Qwen weights frozen. |
| Readout | One softmax over retained entries (exact q·k) and linear-state entries (log φ(q)·φ(k) + decay + bias). Keeping every token reproduces the original model exactly. |
| Always exact | 64 most recent tokens + 4 attention sinks |
| Stage 1 | Layer-wise attention transfer: each Ark layer imitates the original layer's output (relative MSE) + router KL to the full softmax + budget loss. 100M FineWeb-Edu tokens, 20% of sequences replaced by synthetic key-value retrieval documents. 2048-token sequences. |
| Stage 2 | End-to-end distillation from the original model (top-64 KL), 33M tokens, same data mix. |
| Hardware | RTX 4090: stage 1 ~21k tok/s (80 min), stage 2 ~7k tok/s (80 min) |

### Evaluation

- **Matched memory.** Every compressed variant holds the same number of KV entries per group:
  keep·T + 64 + 4. The main Ark variant, `ark_topk`, keeps exactly the keep·T highest router scores per sequence.
  (A plain threshold router keeps a variable fraction per document — from ~10% on long texts to ~50% on short
  SQuAD passages — so it is reported separately and not used for the headline comparison.)
- **Needle in a haystack**: single needle in noise, single needle in an essay, multi-key, UUID values;
  25 examples per cell, 2K–16K tokens. Question wording disjoint from the synthetic training templates.
- **Recall**: SWDE, FDA, SQuAD (hazyresearch/based versions), 300 examples each; exact greedy match of the answer.
- **Perplexity**: 64 × 2048 held-out FineWeb-Edu tokens.
- **Baselines**: StreamingLLM (sinks + recent window of the same total size), random keep + window + linear
  state, window + linear state only, and SnapKV (full attention over the prompt, keeps the top prompt keys of
  the same budget after observing the question — a query-aware upper reference).

---

### Main results (10% memory, 100M-token stage 1 → stage 2)

| | Original | Ark stage 1 | **Ark stage 2** | StreamingLLM | Random keep | SnapKV* |
|---|---|---|---|---|---|---|
| Single essay needle @2K / 4K / 8K / 16K | 100 / 100 / 100 / 100 | 76 / 76 / 72 / 40 | **92 / 88 / 68 / 48** | 12 / 12 / 12 / 12 | 4 / 4 / 4 / 4 | 100 / 100 / 100 / 100 |
| Multi-key needles @2K / 4K / 8K / 16K | 96 / 100 / 92 / 80 | 64 / 60 / 52 / 52 | **72 / 72 / 64 / 52** | 12 / 12 / 12 / 12 | 4 / 4 / 4 / 4 | 60 / 84 / 88 / 80 |
| Single needle in noise (all lengths) | 100 | 100 | 100 | 12 | 4 | 100 |
| SWDE | 80.3 | 28.0 | **35.7** | 12.0 | 16.0 | 73.0 |
| FDA | 77.0 | 26.3 | **29.0** | 12.0 | 13.7 | 45.0 |
| SQuAD | 41.0 | 21.3 | **25.7** | 21.3 | 18.7 | 31.3 |
| Perplexity | 14.15 | 14.75 | 15.07 | 14.73 | – | – |

\* SnapKV reads the question before choosing what to keep; Ark decides as each token arrives.
UUID needles are the weak spot for every compressed method (Ark ≤ 20%; SnapKV 0%, because its pooled selection
fragments long IDs).

Short-context benchmarks (PIQA, HellaSwag, WinoGrande, ARC, LAMBADA) are **identical** for Ark and the
original: their prompts fit inside the 64-token exact window, so they confirm nothing is lost on short inputs
but say nothing about compression.

### Retention sweep (40M-token stage 1 only, `ark_topk`; needles averaged over the four kinds)

| Memory kept | Perplexity | Needles @2K / 4K / 8K | SWDE / FDA / SQuAD | StreamingLLM needles | StreamingLLM SWDE / FDA |
|---|---|---|---|---|---|
| 5% | 14.79 | 53 / 65 / 52 | 16.7 / 20.0 / 22.7 | 7 | 10 / 14 |
| 10% | 14.54 | 68 / 82 / 68 | 23.3 / 30.7 / 23.3 | 13 | 12 / 14 |
| 20% | 14.26 | 90 / 88 / 75 | 38.0 / 54.0 / 28.0 | 20–25 | 17 / 15 |

### Ablation: synthetic retrieval data (10%, 40M tokens)

| | Needles @2K / 4K / 8K | SWDE / FDA / SQuAD | Perplexity |
|---|---|---|---|
| With synthetic data (20% of sequences) | **68 / 82 / 68** | 23.3 / 30.7 / 23.3 | 14.54 |
| Without | 32 / 38 / 35 | 23.3 / 32.0 / 24.0 | 14.55 |

### Ablation: does the linear state help? (main run)

| | Needles (2K, single essay / multi-key) | SWDE / FDA / SQuAD | Perplexity |
|---|---|---|---|
| Ark (threshold, linear state on) | 88 / 72 | 38.0 / 24.3 / 35.7 | 15.04 |
| Ark-evict (same routing, non-kept tokens dropped) | 88 / 52 | 32.0 / 24.3 / 35.3 | 14.80 |
| Window + linear state only (no kept tokens), stage 1 | 4 / 4 | 11.7 / 12.7 / 16.7 | 15.63 |

---

### Conclusions

1. **A learned router is a strong query-agnostic KV-compression policy.** At equal memory it dominates
   recency-based (StreamingLLM) and random selection on every retrieval task and every budget, while matching
   them on perplexity.
2. **It can be retrofitted cheaply.** 0.24% new parameters, frozen backbone, ~3 GPU-hours on a consumer GPU,
   and the model remains exactly the original when every token is kept.
3. **It generalizes in length:** trained on 2K-token sequences, it keeps 48–100% needle accuracy at 16K.
4. **End-to-end distillation matters** for retrieval, even though it slightly hurts perplexity.
5. **The training data decides what the router learns to keep.** Synthetic key-value facts teach needle
   retrieval but not extraction from real documents (SWDE/FDA). Needle scores partly reflect training on
   structurally similar data and should be read with that caveat.
6. **The gap to query-aware selection is large** on real documents (SWDE 36 vs 73 for SnapKV). A router that
   must decide before seeing the question cannot know which attribute of a web page will be asked about.
7. **The linear "memory" is the unsolved part.** Without kept tokens it carries almost no retrievable
   information, and with them it adds little over pure eviction. The paper's two-memory design is not yet
   reproduced here; this is the main open problem.

### Caveats

- One seed per configuration. Needle cells have 25 examples (±~10 points); recall tasks 300 (±~3 points).
- Ablations use a shorter schedule (40M tokens) than the main run (100M); compare within a table only.
- An early evaluation with mis-calibrated routers (Ark at ~19% memory instead of 10%) was discarded; all
  numbers above are at matched memory.
- Memory savings are computed, not measured; no speed claims.
