# ark-qwen: teaching a frozen LLM what to forget

A small learned router decides which tokens stay in the KV cache; the rest are deleted from memory. It's added to
a **frozen** model, whose weights are never changed, and trained in minutes. The router idea comes from
*Ark* ([Not Every Token Deserves Softmax](https://arxiv.org/abs/2612.06276)). This repository retrofits its token
selection onto two existing Qwen models, with a real compressed cache and a Triton sparse-attention kernel.

Write-up: [Teaching a frozen LLM what to forget](https://blog.alvaroibrarod.me/posts/ark-kv-cache/).

## Results

**Qwen4-35B-A3B** ([routers on Hugging Face](https://huggingface.co/alvaroir/ark-qwen4-35b-a3b)): 20,490 router
parameters, 17 minutes of training on one GPU.

| | Original | Ark, 30% kept |
|---|---|---|
| Attention KV cache, one 128K sequence | 2,640 MB | 793 MB (412 MB with FP8) |
| Sequences that fit at 128K on a 96 GB GPU | 4 | ≥ 16 |
| Hard retrieval (RULER-style, 8K + 32K), mean | 86.1 | 83.6 |
| LongBench-v2, ≤ 64K tokens (first setting, min budget 512) | 60.4 | 59.9 |
| Math with thinking, evicting during generation | 12/12 | 12/12 |
| Decode speed, one sequence | same | same |

**Qwen3.5-0.8B-Base** ([routers on Hugging Face](https://huggingface.co/alvaroir/ark-qwen3.5-0.8b)): at 64K tokens
and 30% kept, peak memory at batch 8 is 4.1× lower and decoding runs at 94% of the original speed, with needle
retrieval at 93.8 against 96.5.

It saves memory, not compute: the gain is how many long conversations fit on one GPU. Everything is in
[results/](results/): every table, the settings and the negative results. All numbers come from single runs.

## Install

```bash
git clone https://github.com/AIRLegend/ark-qwen && cd ark-qwen
pip install -e ".[dev]"
pytest              # CPU tests on tiny random models; the Triton kernel tests need a CUDA GPU
```

Python 3.11+, PyTorch 2.15+, transformers 5.27+. Triton (installed on Linux) is only needed for the CUDA kernel;
elsewhere a PyTorch reference runs instead.

## Use

```python
import torch
from huggingface_hub import hf_hub_download
from ark.qwen4 import convert, forward_chunked, load_router, make_ark_cache, pin_prompt_edges, set_expected_length
from ark.qwen4.load import load_model

model = load_model()                    # Qwen/Qwen4-35B-A3B-FP8, about 60 GB on the GPU
convert(model)                          # wraps the 10 indexed-attention layers; weights untouched
load_router(model, hf_hub_download("alvaroir/ark-qwen4-35b-a3b", "router.safetensors"))

cache = make_ark_cache(model, keep=0.3, min_budget=4096)   # kv_fp8=True halves it again
set_expected_length(cache, len(prompt_ids) + max_new)      # budget = 30% of the final length
pin_prompt_edges(cache, len(prompt_ids))                   # never evict the system prompt and the question
logits = forward_chunked(model, torch.tensor([prompt_ids], device="cuda"), cache)   # then decode with chunk=1
```

Full scripts: [examples/qwen4_generate.py](examples/qwen4_generate.py) (`--tiny` runs on a CPU) and
[examples/qwen35_generate.py](examples/qwen35_generate.py).

## Reproduce

Each script runs the whole pipeline (data, training, evaluation) on one rented GPU:

| | GPU | Time | Script |
|---|---|---|---|
| Qwen4-35B-A3B | 96 GB (RTX PRO 6000) | ~6 h (estimate) | [scripts/run_qwen4.sh](scripts/run_qwen4.sh) |
| Qwen3.5-0.8B | 24 GB (RTX 4090) | ~8 h (estimate) | [scripts/run_qwen35.sh](scripts/run_qwen35.sh) |

The steps on their own:

```bash
python -m ark.qwen4.data --out data/qwen4                     # 1,200 chat conversations, 3K-16K tokens
python -m ark.qwen4.train --data data/qwen4 --out runs/q4_router
python -m ark.qwen4.evaluate --router runs/q4_router/router.pt --settings original,ark --tasks niah,ruler,bench
```

`python -m ark.qwen4.evaluate --help` lists the settings and tasks.

## How it works

For Qwen4, in each indexed-attention layer:

1. **Score.** As 4-token blocks enter the cache, a `Linear(2048 → 1)` router gives each one a score.
2. **Keep.** The cache keeps the top `max(keep × length, min_budget)` blocks by score, plus the first block (the
   attention sink), the last 64 tokens and any pinned ranges. It deletes the rest.
3. **Attend.** Qwen4's own indexer still picks each query's top 2,048 tokens, but only among the stored blocks. The
   kernel gathers those blocks straight from the compacted cache.

**Training.** The model is frozen, so training only fits the router. The teacher is the model's own attention $P$
over the blocks its indexer selects, and the loss is $\mathrm{KL}(P \,\|\, rP / \sum rP)$ plus a budget penalty,
where $r$ are the router's keep probabilities. With `keep=1` nothing is evicted, and the tests check that this
reproduces the original model.

Qwen3.5-0.8B works the same way per token, in its 6 full-attention layers. Its training went through two stages
of the paper-faithful version first (in `ark/qwen35/attention.py`, which also holds the baselines: StreamingLLM,
random and SnapKV).

## Layout

```
ark/
  budget.py            budget loss and its adaptive weight (shared)
  qwen4/
    model.py           compressed cache (ArkBlockLayer), attention wrapper, convert / load_router
    kernels.py         Triton sparse block attention, with a PyTorch reference
    load.py            model, tokenizer, chat template, tiny test model
    data.py            training data (LongAlign, OpenThoughts, HotpotQA, Tulu, synthetic recall)
    train.py           router training
    tasks.py           evaluation prompts and metrics
    evaluate.py        every evaluation: settings x tasks
  qwen35/
    attention.py       Ark attention (two memories) and the baseline policies: training and evaluation reference
    cache.py           the real compressed cache used at inference
    convert.py         model loading, conversion, calibration, checkpoints
    synthetic.py       synthetic retrieval and entity-page data
    train_stage1.py    layer-wise attention transfer
    train_stage2.py    end-to-end distillation
    train_router.py    router-only fine-tune (the released checkpoint)
    evaluate.py        matched-memory comparison against the baselines (variants.py, tasks.py)
    bench.py           measured memory and speed
examples/              generation with the released routers
results/               full results for both models
scripts/               end-to-end GPU pipelines
tests/                 exactness, eviction and kernel tests
```

## License

Apache-2.0. The Qwen models have their own licenses.
