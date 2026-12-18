"""Run every variant on every task; results are saved after each (variant, task) so a run can resume.

Smoke test (laptop):
  python -m ark.qwen35.evaluate --ark runs/smoke_stage1/ark.pt --data data/smoke --out runs/smoke_eval \
      --lengths 1024,2048 --n_niah 4 --n_recall 8 --ppl_seqs 4 --ppl_len 1024 --max_recall_len 1024
Full (GPU):
  python -m ark.qwen35.evaluate --ark runs/stage1/ark.pt --data data/full --out runs/eval_stage1 \
      --lengths 2048,4096,8192,16384 --n_niah 25 --n_recall 300 --lmeval
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from ark.qwen35.cache import cache_report, forward_chunked, make_ark_cache, set_expected_length
from ark.qwen35.convert import ark_modules, calibrate_routers, convert_to_ark, load_ark_state_dict, load_qwen
from ark.qwen35.data import PackedTokens, ensure_dir, pick_device
from ark.qwen35.memory import memory, variant_entries
from ark.qwen35.tasks import NIAH_KINDS, RECALL_TASKS, NIAHBuilder, greedy_match, recall_examples
from ark.qwen35.variants import NEEDS_ARK, PROMPT_ONLY, VARIANTS, apply_variant


def realised_keep(model):
    k = [a.stash["route"].float().mean().item() for a in ark_modules(model) if "route" in a.stash]
    return sum(k) / len(k) if k else None


@torch.no_grad()
def run_ppl(model, name, args, device):
    data = PackedTokens(os.path.join(args.data, "val.bin"), args.ppl_len)
    nll, n, keeps = 0.0, 0, []
    for ids in data.sequential(args.batch, limit=args.ppl_seqs):
        ids = ids.to(device)
        if name == "cache":  # streaming through the real cache, chunks of `window` tokens (≈ token by token)
            cache = make_ark_cache(model, keep=args.keep, window=args.window, n_sink=args.n_sink, min_budget=args.min_budget)
            logits = forward_chunked(model, ids, cache, chunk=args.window, logits_from=0)
            model.config._attn_implementation = "eager"
        else:
            apply_variant(model, name, ids.shape[1], args.keep, args.window, args.n_sink)
            logits = model(input_ids=ids, use_cache=False).logits  # model dtype; fp32 only per chunk (248k vocab)
        for b in range(ids.shape[0]):
            for s in range(0, ids.shape[1] - 1, 512):
                e = min(s + 512, ids.shape[1] - 1)
                nll += F.cross_entropy(logits[b, s:e].float(), ids[b, s + 1:e + 1], reduction="sum").item()
        del logits
        n += ids[:, 1:].numel()
        keeps.append(realised_keep(model))
    keeps = [k for k in keeps if k is not None]
    return {"ppl": math.exp(nll / n), "keep": float(np.mean(keeps)) if keeps else None}


@torch.no_grad()
def greedy_match_cached(model, ex, args, device):
    """The real compressed cache: chunked prefill of the prompt, then the answer is decoded token by token
    (teacher-forced; exact iff greedy decoding would emit it). Returns (exact, tok_acc, attn KV bytes)."""
    cache = make_ark_cache(model, keep=args.keep, window=args.window, n_sink=args.n_sink, min_budget=args.min_budget)
    set_expected_length(cache, len(ex.prompt_ids))  # the prompt length is known before prefill
    prompt = torch.tensor([ex.prompt_ids], device=device)
    preds = [forward_chunked(model, prompt, cache, chunk=args.prefill_chunk)[0, -1].argmax().item()]
    for a in ex.answer_ids[:-1]:
        preds.append(forward_chunked(model, torch.tensor([[a]], device=device), cache, chunk=1)[0, -1].argmax().item())
    hits = [p == a for p, a in zip(preds, ex.answer_ids)]
    return all(hits), sum(hits) / len(hits), cache_report(cache)["attn_kv_bytes"]


def run_examples(model, name, examples, args, device):
    rows = []
    if name == "cache":
        for ex in examples:
            exact, tok_acc, kv = greedy_match_cached(model, ex, args, device)
            rows.append({"task": ex.task, "exact": exact, "tok_acc": tok_acc, "kv_bytes": kv, "keep": None, **ex.meta})
        model.config._attn_implementation = "eager"
        return rows
    for ex in examples:
        P = len(ex.prompt_ids)
        apply_variant(model, name, P, args.keep, args.window, args.n_sink, prefill_len=P)
        exact, tok_acc = greedy_match(model, ex, device)
        rows.append({"task": ex.task, "exact": exact, "tok_acc": tok_acc, "keep": realised_keep(model), **ex.meta})
    return rows


def summarise(rows, by):
    out = {}
    for r in rows:
        key = "|".join(str(r[b]) for b in by)
        out.setdefault(key, []).append(r["exact"])
    return {k: round(100 * float(np.mean(v)), 1) for k, v in sorted(out.items())}


def run_lmeval(model, tok, args):
    import lm_eval
    from lm_eval.models.huggingface import HFLM

    lm = HFLM(pretrained=model, tokenizer=tok, batch_size=args.lmeval_batch, max_length=2048)
    res = lm_eval.simple_evaluate(model=lm, tasks=args.lmeval_tasks.split(","), limit=args.lmeval_limit,
                                  log_samples=False, bootstrap_iters=0)
    out = {}
    for task, metrics in res["results"].items():
        for m in ("acc_norm,none", "acc,none", "perplexity,none"):
            if m in metrics:
                out[f"{task}/{m.split(',')[0]}"] = metrics[m]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B-Base")
    ap.add_argument("--ark", default=None)
    ap.add_argument("--data", default="data/smoke")
    ap.add_argument("--out", default="runs/eval")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--tasks", default="ppl,niah,recall")
    ap.add_argument("--keep", type=float, default=0.1)
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--min_budget", type=int, default=0, help="variant 'cache': no eviction below this many kept")
    ap.add_argument("--prefill_chunk", type=int, default=256, help="variant 'cache': prompt prefill chunk size")
    ap.add_argument("--n_sink", type=int, default=4)
    ap.add_argument("--calib_seqs", type=int, default=16, help="held-out 2048-token sequences for calibration")
    ap.add_argument("--no_calibrate", action="store_true", help="keep the trained router threshold as is")
    ap.add_argument("--ppl_len", type=int, default=2048)
    ap.add_argument("--ppl_seqs", type=int, default=64)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lengths", default="2048,4096,8192")
    ap.add_argument("--niah_kinds", default=",".join(NIAH_KINDS))
    ap.add_argument("--n_niah", type=int, default=25)
    ap.add_argument("--recall_tasks", default=",".join(RECALL_TASKS))
    ap.add_argument("--n_recall", type=int, default=300)
    ap.add_argument("--max_recall_len", type=int, default=4096)
    ap.add_argument("--lmeval", action="store_true")
    ap.add_argument("--lmeval_tasks", default="piqa,hellaswag,winogrande,arc_easy,arc_challenge,lambada_openai")
    ap.add_argument("--lmeval_limit", type=int, default=None)
    ap.add_argument("--lmeval_batch", type=int, default=16)
    ap.add_argument("--lmeval_variants", default="original,ark")
    ap.add_argument("--query_chunk", type=int, default=1024)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = pick_device(args.device)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    ensure_dir(args.out)
    res_path = os.path.join(args.out, "results.json")
    results = json.load(open(res_path)) if os.path.exists(res_path) else {}
    results["_args"] = vars(args)

    model, tok = load_qwen(args.model, dtype=dtype, device=device)
    convert_to_ark(model, query_chunk=args.query_chunk)
    variants = args.variants.split(",")
    if args.ark:
        load_ark_state_dict(model, torch.load(args.ark, map_location="cpu"))
        if not args.no_calibrate:
            # Match the learned router's average retention to the target on held-out data.
            calib = PackedTokens(os.path.join(args.data, "val.bin"), min(args.ppl_len, 2048), seed=123)
            calibrate_routers(model, calib.random_batch(args.calib_seqs).to(device), keep_frac=args.keep,
                              sequential=True, window=args.window, n_sink=args.n_sink)
    else:
        variants = [v for v in variants if v not in NEEDS_ARK]
        print("no --ark given: skipping", NEEDS_ARK)

    tasks = args.tasks.split(",")
    lengths = [int(x) for x in args.lengths.split(",")]
    niah, recall = None, {}
    if "niah" in tasks:
        essay = np.memmap(os.path.join(args.data, "val.bin"), dtype=np.uint32, mode="r")
        niah = NIAHBuilder(tok, np.asarray(essay), tok.eos_token_id, seed=args.seed).suite(
            args.niah_kinds.split(","), lengths, args.n_niah)
    if "recall" in tasks:
        for name in args.recall_tasks.split(","):
            recall[name] = recall_examples(tok, name, args.n_recall, args.max_recall_len, seed=args.seed)

    def save():
        json.dump(results, open(res_path, "w"), indent=1)

    for v in variants:
        R = results.setdefault(v, {})
        t0 = time.time()
        if "ppl" in tasks and "ppl" not in R and v not in PROMPT_ONLY:
            R["ppl"] = run_ppl(model, v, args, device)
            print(f"[{v}] ppl {R['ppl']}", flush=True)
            save()
        if niah is not None and "niah" not in R:
            rows = run_examples(model, v, niah, args, device)
            R["niah"] = {"by_kind_len": summarise(rows, ["kind", "length"]),
                         "by_len": summarise(rows, ["length"]),
                         "mean": round(100 * float(np.mean([r["exact"] for r in rows])), 1),
                         "rows": rows}
            print(f"[{v}] niah {R['niah']['by_kind_len']}", flush=True)
            save()
        for name, exs in recall.items():
            if f"recall_{name}" not in R:
                rows = run_examples(model, v, exs, args, device)
                R[f"recall_{name}"] = {"acc": round(100 * float(np.mean([r["exact"] for r in rows])), 1),
                                       "keep": float(np.mean([r["keep"] for r in rows if r["keep"] is not None] or [np.nan])),
                                       "rows": rows}
                print(f"[{v}] {name} {R[f'recall_{name}']['acc']}", flush=True)
                save()
        if args.lmeval and v in args.lmeval_variants.split(",") and "lmeval" not in R:
            apply_variant(model, v, 2048, args.keep, args.window, args.n_sink)
            R["lmeval"] = run_lmeval(model, tok, args)
            print(f"[{v}] lm-eval {R['lmeval']}", flush=True)
            save()
        R["seconds"] = R.get("seconds", 0) + time.time() - t0
        save()

    # Memory per sequence at each NIAH length (millions of stored values).
    results["_memory"] = {}
    for T in lengths:
        e = variant_entries(T, args.keep, args.window, args.n_sink)
        results["_memory"][T] = {
            "original": memory(T, T, False)["total"] / 1e6,
            "ark_style": memory(T, e, True)["total"] / 1e6,
            "eviction": memory(T, e, False)["total"] / 1e6,
        }
    save()
    print_table(results, variants, lengths, recall.keys())


def print_table(results, variants, lengths, recall_names):
    cols = ["ppl"] + [f"niah@{L}" for L in lengths] + [f"{n}" for n in recall_names]
    print("\n| variant | " + " | ".join(cols) + " |")
    print("|---" * (len(cols) + 1) + "|")
    for v in variants:
        R = results.get(v, {})
        cells = [f"{R['ppl']['ppl']:.2f}" if "ppl" in R else "–"]
        cells += [str(R["niah"]["by_len"].get(str(L), "–")) if "niah" in R else "–" for L in lengths]
        cells += [str(R[f"recall_{n}"]["acc"]) if f"recall_{n}" in R else "–" for n in recall_names]
        print(f"| {v} | " + " | ".join(cells) + " |")
    print("\nmemory (M values / sequence):", json.dumps(results["_memory"]))


if __name__ == "__main__":
    main()
