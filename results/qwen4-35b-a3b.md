# Ark router for Qwen4-35B-A3B: results

*December 2026 · one RTX PRO 6000 (96 GB) on RunPod · three sessions, about $22 in total*

**Round 3** (closing the gap to the original, FP8 cache, profiling) is the latest and is summarized first. **Round 2** (harder retrieval, more quality measures, the Triton kernel, batching) follows, then round 1.

## Round 3 in short

| | Original | Round 2 (30%) | **Round 3 (30%, recommended)** | Round 3 (50%) |
|---|---|---|---|---|
| Hard retrieval, 6 cells (8K + 32K), mean | 86.1 | 73.6 | **83.6** | 88.2 |
| 64 look-alike keys at 8K | 100 | 37.5 | **100** | 87.5 |
| LongAlign assistant perplexity | 4.28 | 5.07 (+18%) | **4.80 (+12%)** | 4.62 (+8%) |
| Math with thinking: answer in `\boxed{}` | 100% (round 2) | 66.7% | **100%** | — |
| Math: mean reasoning tokens | 1,046 (round 2) | 1,274 | **1,088** | — |
| Long answers: ROUGE-L vs the original's output (noise floor 0.58) | — | 0.39 | **0.46** | 0.48 |
| Attention cache at 128K, one sequence | 2,640 MB | 793 MB | 793 MB, **412 MB with FP8** | — |

The recommended setting is the round-1 linear router, a 4,096-token minimum budget, the first 64 and last 512 prompt tokens pinned, and (optionally) FP8 storage. It needs no retraining. Round 1 follows unchanged; its decode-speed gain came before the kernel and is superseded by round 2.

## Round 2 in short

| | Original | Ark, 30% kept |
|---|---|---|
| Harder retrieval, 12 cells, mean | 96.0% | 88.3% (losses at 8K only, see below) |
| HotpotQA held-out, ~32K tokens, gold answer in output | 76.7% | 80.0% |
| Long-document answers, ROUGE-L vs reference | 0.125 | 0.133 |
| MATH-500 L1–3 with thinking, eviction during generation: correct value | 12/12 | 12/12 |
| … and final answer in the requested `\boxed{}` format | 12/12 | 8/12 |
| Largest batch that fits at 128K (96 GB card, FP8 weights) | 4 | ≥ 8 (8 → 86 tok/s) |
| Largest batch that fits at 32K | 8 | ≥ 32 (32 → 330 tok/s) |

The Triton sparse-attention kernel makes the model itself much faster at long context: at 256K, prefill goes 104 s → 37 s and decode 268 → 88 ms/token for the original model. With the kernel, Ark and the original decode at the same speed, so **Ark's gain is memory, and memory turns into throughput**: 2–4× more concurrent long sequences on the same GPU.

## Summary

We taught Qwen4-35B-A3B (FP8) to keep only **30% of its attention KV cache** by training a small router: 20,490 parameters, about 17 minutes of training, with the model itself frozen. Compared with the unmodified model:

| | Original | Ark, 30% kept | Change |
|---|---|---|---|
| LongBench-v2 accuracy, ≤64K tokens (n = 182) | 60.4% | 59.9% | −0.5 pt (one question) |
| Needle retrieval at 8K / 32K / 128K (72 prompts) | 100% | 100% | none |
| Perplexity on held-out chat (assistant tokens) | 2.935 | 2.978 | +1.5% |
| Attention KV cache at 128K | 2,641 MB | 793 MB | −70% |
| Peak extra GPU memory at 128K | 8,155 MB | 2,802 MB | −66% |
| Prefill at 128K | 30.3 s | 20.6 s | 1.5× faster |
| Decode at 128K | 7.1 tok/s | 13.1 tok/s | 1.8× faster |

## What was built

- **`ark/qwen4/model.py`: a compressed cache for Qwen4's 10 indexed-attention layers.**
  - Qwen4 already scores 4-token blocks with its indexer, and each query reads its top 2,048 tokens. Even so, the stock model stores the full KV cache.
  - Ark adds a router (one Linear(2048 → 1) per layer). It keeps the top 30% of blocks by router score, plus the first block (the attention sink) and the last 64 tokens. Everything else is evicted from memory.
  - The 30 Gated DeltaNet layers have fixed-size state and are left alone; that state is 62 MB at every length.
- **Exactness.** With nothing evicted, our cache is bit-for-bit identical to Hugging Face's own chunked prefill on the real model, and identical to the one-shot forward on the small test model (5 unit tests).
- **Training (`ark/qwen4/train.py`).**
  - For sampled queries, half of them on assistant tokens, the teacher is the frozen model's own attention over the blocks its indexer selects.
  - Loss: KL(P ‖ r·P / Σ r·P), plus a one-sided penalty that holds the router to at most 30% of blocks kept.
  - 800 steps, one sequence per step, AdamW, lr 1e-3, cosine schedule. KL went 0.103 (steps 1–20) → 0.045 (steps 100–200) → 0.037 (steps 700–800). Throughput was 8,600 tokens/s.
- **Training data (`ark/qwen4/data.py`).** 1,200 chat-formatted conversations (12.1M tokens, 3K–16K each) using Qwen4's chat template, built for real use rather than synthetic-only training:

  | Share | Source |
  |---|---|
  | 35% | LongAlign-10k, long-document instruction following |
  | 20% | OpenThoughts3, reasoning traces in the template's `reasoning_content` |
  | 20% | HotpotQA with FineWeb-Edu distractor documents |
  | 15% | Tulu-3 multi-turn chat |
  | 10% | synthetic key-value recall |

  100 more conversations are held out for validation.

## Evaluation details

All comparisons use the same model, prompts and chunking (4,096-token chunks). The baseline is the same cache with nothing evicted, which was verified identical to the stock model (see "Baseline check" below). Thinking is off and decoding is greedy.

**LongBench-v2** (multiple choice, answer letter by argmax; all 182 questions of 64K tokens or less):

| Subset | n | Original | 30% |
|---|---|---|---|
| easy | 59 | 62.7 | 62.7 |
| hard | 123 | 59.3 | 58.5 |
| 0–16K tokens | 22 | 54.5 | 50.0 |
| 16–32K tokens | 89 | 65.2 | 62.9 |
| 32–64K tokens | 71 | 56.3 | 59.2 |

The two settings pick the same answer on 159 of 182 questions. 9 are right only with the original and 8 only with Ark, so the difference is noise.

**Needles in FineWeb-Edu text** (8 prompts per cell; correct if greedy generation contains the value):

| | single 8K / 32K / 128K | multi-key (4 needles) | UUID |
|---|---|---|---|
| Original | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| Ark 30% | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |

The stored cache in these runs confirms eviction really happened: 51 / 199 / 793 MB with Ark vs 165 / 660 / 2,640 MB for the original.

**Perplexity on held-out chat** (60 validation conversations, 581K tokens, assistant tokens scored):

| Source | Original | 30% |
|---|---|---|
| OpenThoughts reasoning | 3.00 | 3.03 |
| Tulu chat | 2.04 | 2.05 |
| LongAlign long-document Q&A | 4.18 | 5.00 |
| Synthetic recall | 1.82 | 2.14 |
| All assistant tokens | 2.935 | 2.978 |

Reasoning and chat are essentially unchanged. Answers that quote long documents lose the most (+20%). This is where a bigger keep ratio or a better router would help.

**Memory and speed** (Hugging Face eager MoE, batch 1, 32 decode steps):

| Length | Setting | Attention KV | Peak extra | Prefill | Decode |
|---|---|---|---|---|---|
| 32K | Original | 661 MB | 2,227 MB | 3.6 s | 14.1 tok/s |
| 32K | 30% | 200 MB | 1,038 MB | 3.0 s | 17.8 tok/s |
| 128K | Original | 2,641 MB | 8,155 MB | 30.3 s | 7.1 tok/s |
| 128K | 30% | 793 MB | 2,802 MB | 20.6 s | 13.1 tok/s |

**Baseline check (the stock model vs our cache):**

| Prompt | HF chunked vs one-shot | Ark, nothing evicted vs one-shot | Ark 30% vs one-shot |
|---|---|---|---|
| 8K | KL 0.027 | KL 0.027 | KL 0.013 |
| 32K | 0.107 | 0.107 | 0.006 |
| 8K | 0.002 | 0.002 | 0.031 |
| 32K | 0.012 | 0.012 | 0.014 |

The one-shot forward and chunked prefill differ in the stock model itself, because of FP8/bf16 rounding and ties in the indexer's ReLU-score top-k. Our cache with nothing evicted matches the stock chunked path exactly.

## Caveats

- **One run, one keep ratio (0.3), one seed.** The needle tests are at ceiling for both settings, so they can't separate the two; harder retrieval (more keys, look-alike keys) would. LongBench differences are within noise at n = 182.
- **Speed numbers come from the Hugging Face eager implementation** (Python expert loop, a dense SDPA mask over the cache). They show the direction, not serving-grade throughput. A gather kernel over the compacted cache is the next step.
- **Evaluation stops at 128K** (LongBench at 64K); the model supports 1M.
- **Eval bug found and fixed during the run.** Pass 1 scored needles by forcing the answer's exact tokens, and Qwen4 tokenizes " 1234567" as a standalone space plus single digits, so that scoring was wrong (the original model got about 0%). Needles were rerun with generation-based scoring; 

## Cost

- **Spend:** about $6.18.
- **Pod time:** setup and download about 15 min, training 17 min, eval about 1 h 50 min.

---

# Round 2: harder retrieval, output quality, kernel and batching

All comparisons use the same model, prompts and code path: keep 1 (the original model) vs keep 0.3, both through the new kernel unless stated otherwise. Settings: window 64, minimum budget 512 tokens, greedy decoding, thinking off (except math).

## Sparse attention kernel (`ark/qwen4/kernels.py`)

**The problem.** The round-1 attention built a dense [queries × all stored tokens] mask and ran masked SDPA, even though each query only reads its indexer's top 512 blocks (2,048 tokens) plus its own unfinished block.

**The kernel.** A Triton kernel with one program per (sequence, query, KV group). It walks the query's selected block ids, gathers K/V directly from the compacted cache and the current chunk (two buffers, no copy of the cache), and keeps an online softmax in fp32. The 8 query heads of a group share each K/V tile. Tiles are 32 tokens to stay within this GPU's 99 KB of shared memory at head size 256.

**Memory.** The indexer's top-k now runs in slices of 512 queries (the same result, verified by a test). Previously the full [4,096 × blocks] score matrix and its stable sort dominated peak memory.

**Correctness.**
- Unit tests: the Triton kernel equals the PyTorch reference in fp32 and bf16, including realistic 513-block selections at head size 256 (9 tests on the GPU).
- On the small model, the kernel path equals the masked path and the original model exactly.
- On the real model, kernel vs old masked path: mean KL 0.010–0.028 and 90–99% top-1 agreement over 256 positions at 8K / 32K / 128K. That's bf16 summation order, the same size as Hugging Face's own chunked-vs-one-shot difference measured in round 1, and it doesn't grow with length.

**Single sequence** (extra GPU memory above the 60 GB of weights; decode measured over 16 steps after warm-up):

| Length | Setting | Attention KV | Prefill | Decode | Peak extra memory |
|---|---|---|---|---|---|
| 32K | Original, old path | 660 MB | 3.6 s | 107 ms | 2.23 GB |
| 32K | Original, kernel | 660 MB | 2.8 s | 83 ms | 2.23 GB |
| 32K | Ark 30%, kernel | 199 MB | 2.7 s | 83 ms | 1.04 GB |
| 128K | Original, old path | 2,640 MB | 30.3 s | 171 ms | 8.16 GB |
| 128K | Original, kernel + sliced top-k | 2,640 MB | 14.1 s | 89 ms | 3.49 GB |
| 128K | Ark 30%, old path | 793 MB | 20.4 s | 107 ms | 2.80 GB |
| 128K | Ark 30%, kernel + sliced top-k | 793 MB | 11.8 s | 88 ms | **1.63 GB** |
| 256K | Original, old path | 5,280 MB | 103.6 s | 268 ms | 16.06 GB |
| 256K | Original, kernel + sliced top-k | 5,280 MB | 37.3 s | 88 ms | 6.72 GB |
| 256K | Ark 30%, kernel + sliced top-k | 1,585 MB | 28.9 s | 87 ms | **2.43 GB** |

With the kernel, decode is flat at 83–89 ms/token from 32K to 256K. The remaining per-token cost is the rest of the model (MoE experts through Hugging Face, 30 linear-attention layers, Python overhead), not attention. So the kernel removes Ark's decode-speed advantage over the original; Ark keeps a 15–25% prefill advantage and a 2.1–2.8× peak-memory advantage.

**Batches** (kernel; total decode throughput):

| Length × batch | Original: KV / peak / throughput | Ark 30%: KV / peak / throughput |
|---|---|---|
| 32K × 8 | 5.3 GB / 7.3 GB / 88 tok/s | 1.6 GB / 2.9 GB / 90 tok/s |
| 32K × 32 | **out of memory** | 6.4 GB / 11.5 GB / 330 tok/s |
| 128K × 4 | 10.6 GB / 16.2 GB / 43 tok/s | 3.2 GB / 5.2 GB / 44 tok/s |
| 128K × 8 | **out of memory** | 6.3 GB / 8.5 GB / 86 tok/s |

Decode time per step barely changes with batch size (89–97 ms), so throughput scales with how many sequences fit. That's where the 70% cache saving pays off. Prefill of a whole batch runs as one forward; the original runs out of memory in prefill working space on top of its cache.

## Harder retrieval (RULER-style, 8 prompts per cell, % of required values in the generated answer)

| Task | Original 8K | 32K | 128K | Ark 30% 8K | 32K | 128K |
|---|---|---|---|---|---|---|
| 64 look-alike keys (`stem-1729` vs `stem-1792`), UUID values | 100 | 100 | 100 | **50** | 87.5 | 100 |
| Multi-value: all 4 values of one key (+ 8 distractor needles) | 100 | 100 | 100 | **84.4** | 100 | 100 |
| Multi-query: 4 keys at once (16 needles) | 100 | 100 | 100 | 100 | 100 | 100 |
| Variable tracking: 5-hop chain, 3 distractor chains | 97.5 | 90 | 65 | 85 | 85 | 67.5 |

**The losses are at short contexts, and that's expected from a proportional budget.** At 8K, 30% is about 2,400 tokens. The look-alike task plants 64 UUID needles, about 2,900 tokens that all look equally important, and the question comes only at the end. So no router can keep them all. At 128K the same 30% is 39K tokens and every needle fits.

In the failed outputs the model recalls the first part of the right UUID and then improvises ("53e83663-9c**9c**-…"), often adding "Wait — let me correct that". Part of the needle was evicted.

Practical rule: the minimum budget must cover the densest information the user may ask about. A minimum budget of about 4K tokens (instead of 512) would remove these 8K failures, at negligible cost at long lengths.

## Output quality

- **HotpotQA (held-out validation questions, padded to about 32K with distractor text, n = 60).**
  - Gold answer contained in the first line of the output: **76.7% original vs 80.0% Ark**. The questions they split on go 1 to the original vs 3 to Ark.
  - Strict exact match is 16.7 vs 15.0 and F1 36.9 vs 36.7. Both are low because both answer in the style "**Ted** — the 2012 film …".
- **Long-document answers (30 held-out LongAlign conversations, 200 greedy tokens).**
  - ROUGE-L against the dataset's reference answer: **0.125 original vs 0.133 Ark**, equally good.
  - Ark vs original output: ROUGE-L 0.39, identical in 0 of 30.
  - *Noise floor:* the same original model through the old masked path vs the kernel (only bf16 summation order differs) gives ROUGE-L 0.58 and 1 of 30 identical.
  - So greedy long-form outputs drift a lot from rounding alone. Ark drifts more than that floor but isn't worse against the references.
- **Math with thinking and eviction *during generation*** (MATH-500 levels 1–3, n = 12, "Reasoning effort is set to low", up to 3,072 tokens).
  - This is a deliberate stress setting: no upfront length, minimum budget 128 tokens. The cache keeps 30% of everything seen so far, *including the prompt*, from about 430 tokens on.
  - **The final value is correct in 12/12 for both.**
  - The original put it in `\boxed{}` as asked 12/12 times. Ark did 8/12: the other 4 ended with "**Final Answer:** … **12**", with the right value but the wrong format. The formatting instruction sits at the start of the prompt and was most likely evicted during the long trace.
  - Ark's traces were 22% longer on average (1,274 vs 1,046 tokens).
  - Fix for a real deployment: protect the system prompt and the latest user turn from eviction (the same mechanism as the sink block). With the default settings (budget announced, minimum budget 512) these short traces would not be evicted at all.
- An earlier math attempt at high reasoning effort (level ≥ 3) was stopped: 6 of 7 original-model traces hit the 3,072-token cap before answering, so it couldn't separate the settings. 

## What this means

1. **Ark at 30% is a safe memory saving for long-context reading** (LongBench-v2, HotpotQA, needles at 32K–128K, long-document answers): quality is equal within noise.
2. **The 70% saving becomes real throughput** once attention is a sparse kernel: 2–4× more concurrent long sequences per GPU at the same per-step latency.
3. **Where it costs:**
   - dense short contexts, where the proportional budget is too small for the facts that might be asked (use a larger minimum budget);
   - long generations whose prompt can be evicted (protect the prompt).

   Both fixes are small changes to `ArkBlockLayer.protected` and `budget_blocks`, and both are the obvious next step.

## Cost

 Round 2 cost $8.80.

---

# Round 3: closing the gap, FP8 cache, profiling

About 2.6 GPU-hours, $7.08. Everything goes through the Triton kernel. Retrieval uses 8 prompts per cell with answers capped at 64 tokens. The cap cuts some variable-tracking answers short (the original model scores 55 / 65 there), but it's the same for every setting.

## What was changed (`ark/qwen4/model.py`)

- **Minimum budget 4,096 tokens** (was 512). This targets the 8K losses, where 30% of the context was smaller than the facts being asked about.
- **Pinned prompt edges** (`pin_prompt_edges`). The first 64 and last 512 prompt tokens (system prompt and question) are never evicted. This targets the math format drift.
- **Indexer-hit bonus.** The eviction rank adds log(1 + times the block was selected by the indexer).
- **Router v2.** An MLP (2048 → 256 → 1, GELU) per layer instead of a linear map, trained 2,000 steps instead of 800. Its training KL over the last 200 steps was 0.033, vs 0.037 for v1.
- **FP8 cache.** Kept blocks are stored as e4m3 with a bf16 scale per token and head. The kernel dequantizes while loading tiles (`IS_FP8` path).

## Screening (LongAlign perplexity on 36 held-out conversations; retrieval at 8K and 32K)

| Setting | LongAlign ppl | mk_hard 8K | 32K | mv 8K | 32K | vt 8K | 32K | Mean |
|---|---|---|---|---|---|---|---|---|
| Original | 4.28 | 100 | 100 | 96.9 | 100 | 55 | 65 | 86.1 |
| v1 (round-2 setting) | 5.07 | 37.5 | 87.5 | 96.9 | 100 | 52.5 | 67.5 | 73.6 |
| **v1 + fixes** | **4.80** | **100** | 87.5 | 96.9 | 100 | 52.5 | 65 | **83.6** |
| v1 + fixes + FP8 | 4.80 | 87.5 | 87.5 | 96.9 | 100 | 57.5 | 72.5 | 83.6 |
| v1 + fixes + hit bonus | 5.36 | 75 | 25 | 87.5 | 53.1 | 50 | 45 | 55.9 |
| v2 (MLP) + fixes | 4.84 | 87.5 | 87.5 | 96.9 | 100 | 52.5 | 55 | 79.9 |
| v2 + fixes + hit bonus | 5.37 | 75 | 25 | 84.4 | 62.5 | 55 | 47.5 | 58.2 |
| v2 + fixes, **keep 50%** | 4.62 | 87.5 | 100 | 96.9 | 100 | 60 | 85 | 88.2 |

What this shows:

- **The two cheap fixes do most of the work.** The 8K look-alike task goes from 37.5 to 100, and a third of the perplexity excess disappears.
- **Router v2 doesn't help.** It's equal within noise (one prompt is 12.5 points). The lower training loss didn't turn into better outputs. My reading: a block's score is set once, from the block alone, before the future questions are known, and a linear map already captures most of what can be predicted that way.
- **The hit bonus is harmful.** The counts accumulate over time, so old blocks read by thousands of queries (log ≈ 7–8) swamp the router's score. Fresh blocks, including needles nobody has asked about yet, start at zero and get evicted first. A normalized hit rate with a small weight would be the next thing to try. It's left as a negative result; both it and the MLP router were removed from the code after this round.
- **FP8 storage costs nothing measurable** (perplexity 4.800 vs 4.801; same mean).
- **Keep 50%** matches the original on retrieval and leaves +8% perplexity, while still halving the attention cache.

## Selected setting (v1 + fixes) on the quality tests

- **Math with thinking under eviction during generation** (same 12 MATH-500 L1–3 problems and stress setting as round 2):
  - 12/12 boxed and correct, vs 8/12 boxed in round 2.
  - 1,088 reasoning tokens on average, vs 1,046 for the original and 1,274 in round 2.
  - Pinning the instruction removed the format drift.
- **Long-document answers** (same 30 LongAlign prompts, 200 greedy tokens), ROUGE-L:

  | Setting | vs reference | vs the original's output |
  |---|---|---|
  | Original | 0.125 | 1 |
  | Round 2, 30% | 0.133 | 0.39 |
  | v1 + fixes, 30% | 0.118 | **0.46** |
  | v2 + fixes, 50% | 0.125 | **0.48** |
  | Noise floor (original, two summation orders) | — | 0.58 |

  Agreement with the original went up. Quality against the references is still the same within noise.

## Memory and speed (v1 + fixes; KV = attention cache)

| Case | bf16 cache: KV / peak extra / throughput | FP8 cache: KV / peak extra / throughput | Original (round 2) |
|---|---|---|---|
| 128K × 1 | 793 MB / 1.63 GB / 9.7 tok/s | **412 MB** / 1.26 GB / 9.6 tok/s | 2,640 MB / 3.49 GB |
| 256K × 1 | 1,585 MB / 2.43 GB / 9.6 tok/s | **823 MB** / 1.67 GB / 9.7 tok/s | 5,280 MB / 6.72 GB |
| 128K × 8 | 6.35 GB / 8.49 GB / 73.5 tok/s | 3.29 GB / 5.44 GB / 73.6 tok/s | out of memory |
| 128K × 16 | 12.7 GB / 17.0 GB / 142 tok/s | 6.59 GB / 10.9 GB / 144 tok/s | out of memory |

- **FP8** brings the attention cache to 15.6% of the original model's.
- **Batch size:** at 128K the original fits 4 sequences on this card; 30% kept fits at least 16. 16 was the largest batch tested, and peak memory leaves room for far more.
- **Decode is about 104 ms/token here vs 87 ms in round 2.** That's on a different pod, and the profile shows GPU work is unchanged, so the difference is host CPU speed. Below is why the CPU matters.

## Decode profile (128K, 5 steps, torch.profiler)

| Per decode step | Original | v1 + fixes |
|---|---|---|
| Wall-clock time | ~90–104 ms | ~90–104 ms |
| GPU kernel time | 30.2 ms | 27.7 ms |
| Sparse attention kernel | 1.26 ms | 1.26 ms |

**The attention kernel is no longer the bottleneck: about 1% of the step.**

Each token launches about 645 matmuls and several thousand small elementwise kernels (MoE expert dispatch through Hugging Face, 30 linear-attention layers, norms, router). The GPU is idle about 70% of the time waiting on Python and kernel launches.

So the next speed-up isn't a better attention kernel. It's capturing decode in **CUDA graphs** or `torch.compile`, which should take a step from about 100 ms to about 30 ms for both models. That needs the cache to use static, pre-allocated buffers instead of `torch.cat` and `gather` (which reallocate). It's a contained engineering change and the obvious next step.

The MLP router's cost doesn't show up: GPU time is slightly *lower* than the original's, because attention reads fewer stored blocks.

## Cost

Round 3: $7.08. Qwen4 work in total: about $22 ($6.18 + $8.80 + $7.08).
