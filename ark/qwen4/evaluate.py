"""Evaluate Qwen4-35B-A3B with the Ark cache against the original model.

The original model is the same code with keep = 1 (nothing is evicted; the `check` task verifies it matches the
stock model). Every setting runs through the same prompts and code path. Results go to <out>/results.json as
results[task][setting], and a rerun skips what is already there.

Settings (--settings):
    original   keep 1
    ark_r1     keep 0.3, minimum budget 512, no pins (the setting of rounds 1-2)
    ark        keep 0.3, minimum budget 4,096, prompt edges pinned (recommended)
    ark_fp8    ark, with the kept blocks stored in FP8
    ark50      ark at keep 0.5

Tasks (--tasks):
    check      stock model vs cache logits, and sparse kernel vs dense-masked reference
    ppl        perplexity of assistant tokens on held-out chat (data/qwen4/val.npz), per source
    niah       needle retrieval          ruler      harder retrieval (look-alike keys, multi-value, ...)
    longbench  LongBench-v2              hotpot     HotpotQA in ~32K tokens of distractors
    agree      long-document answers: ROUGE-L vs the reference and vs the original model's output
    math       MATH-500 with thinking, evicting during generation (budget follows the tokens seen, minimum 128)
    bench      memory, prefill and decode speed for --bench "length:batch,batch;..."
    profile    torch.profiler of decode steps at 128K

    python -m ark.qwen4.evaluate --router router.safetensors --settings original,ark --tasks niah,ruler
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from ark.qwen4 import tasks
from ark.qwen4.data import Sequences
from ark.qwen4.load import MODEL_ID, load_model, load_tokenizer
from ark.qwen4.model import (cache_report, convert, forward_chunked, load_router, make_ark_cache, pin_prompt_edges,
                             restore_attn_impl, set_backend, set_expected_length, text_backbone)


@dataclass(frozen=True)
class Setting:
    keep: float
    min_budget: int = 4096
    pins: bool = True
    kv_fp8: bool = False


SETTINGS = {
    "original": Setting(keep=1.0),
    "ark_r1": Setting(keep=0.3, min_budget=512, pins=False),
    "ark": Setting(keep=0.3),
    "ark_fp8": Setting(keep=0.3, kv_fp8=True),
    "ark50": Setting(keep=0.5),
}


class Evaluator:
    def __init__(self, model, tok, args):
        self.model, self.tok, self.args = model, tok, args
        self.dev = args.device
        self.stop = tok.convert_tokens_to_ids("<|im_end|>")

    def cache(self, s: Setting, prompt_len: int, expected: int | None, min_budget: int | None = None):
        """expected=None: no announced length, so the budget follows the tokens seen (eviction during generation)."""
        c = make_ark_cache(self.model, keep=s.keep, window=self.args.window, kv_fp8=s.kv_fp8,
                           min_budget=s.min_budget if min_budget is None else min_budget)
        if expected:
            set_expected_length(c, expected)
        if s.pins:
            pin_prompt_edges(c, prompt_len)
        return c

    @torch.no_grad()
    def generate(self, s: Setting, prompt: list[int], max_new: int, announce: bool = True, min_budget=None):
        """Greedy generation. Returns (text, generated tokens, attention KV bytes)."""
        c = self.cache(s, len(prompt), len(prompt) + max_new if announce else None, min_budget)
        nxt = forward_chunked(self.model, torch.tensor([prompt], device=self.dev), c, chunk=self.args.chunk)[0, -1].argmax()
        out = [int(nxt)]
        while len(out) < max_new and out[-1] != self.stop:
            nxt = forward_chunked(self.model, nxt.view(1, 1), c, chunk=1)[0, -1].argmax()
            out.append(int(nxt))
        n = len(out)
        if out[-1] == self.stop:
            out = out[:-1]
        return self.tok.decode(out), n, cache_report(c)["attn_kv_bytes"]

    @torch.no_grad()
    def last_logits(self, s: Setting, prompt: list[int], logits_from: int | None = None):
        c = self.cache(s, len(prompt), len(prompt))
        return forward_chunked(self.model, torch.tensor([prompt], device=self.dev), c, chunk=self.args.chunk,
                               logits_from=logits_from)[0].float()

    # ------------------------------------------------------------------------------------------------- tasks
    def retrieval(self, s, exs, max_new):
        """Share of the expected values that appear in the greedy answer."""
        rows = []
        for ex in exs:
            text, _, kv = self.generate(s, ex["prompt"], max_new)
            answers = ex.get("answers") or [ex["value"]]
            rows.append({"task": ex["task"], "length": ex["length"], "depth": ex["depth"], "answers": answers,
                         "output": text, "score": float(np.mean([a in text for a in answers])), "kv_bytes": kv})
        cells = {}
        for r in rows:
            cells.setdefault(f"{r['task']}|{r['length']}", []).append(r["score"])
        return {"mean": 100 * float(np.mean([r["score"] for r in rows])),
                "by_cell": {k: 100 * float(np.mean(v)) for k, v in cells.items()}, "rows": rows}

    def longbench(self, s, exs):
        letters = [self.tok(c, add_special_tokens=False)["input_ids"][0] for c in "ABCD"]
        rows = []
        for ex in exs:
            pred = "ABCD"[int(self.last_logits(s, ex["prompt"])[-1, letters].argmax())]
            rows.append({k: ex[k] for k in ("id", "length", "difficulty", "domain", "label")} | {"pred": pred})
        return {"acc": 100 * float(np.mean([r["pred"] == r["label"] for r in rows])), "n": len(rows), "rows": rows}

    def hotpot(self, s, exs):
        rows = []
        for ex in exs:
            text = self.generate(s, ex["prompt"], 32)[0]
            em, f1 = tasks.em_f1(text.strip().split("\n")[0], ex["answer"])
            rows.append({"id": ex["id"], "answer": ex["answer"], "output": text, "em": em, "f1": f1,
                         "contains": ex["answer"].lower() in text.lower()})
        return {m: 100 * float(np.mean([r[m] for r in rows])) for m in ("em", "f1", "contains")} | {"rows": rows}

    def math(self, s, exs):
        rows = []
        for ex in exs:
            text, n, _ = self.generate(s, ex["prompt"], self.args.math_new, announce=False, min_budget=128)
            pred = tasks.boxed(text)
            rows.append({"id": ex["id"], "answer": ex["answer"], "pred": pred, "gen_tokens": n, "tail": text[-400:],
                         "boxed_correct": tasks.math_norm(pred) == tasks.math_norm(ex["answer"])})
        return {"boxed_acc": 100 * float(np.mean([r["boxed_correct"] for r in rows])),
                "mean_tokens": float(np.mean([r["gen_tokens"] for r in rows])), "rows": rows}

    @torch.no_grad()
    def ppl(self, s, seqs, n):
        """Assistant-token perplexity, prefilled 2,048 tokens at a time so later chunks only see what was kept."""
        acc = {}
        for i in range(min(n, len(seqs))):
            ids, asst, src = seqs.get(i)
            ids, asst = torch.from_numpy(ids).to(self.dev), torch.from_numpy(asst).to(self.dev)
            T = ids.numel()
            c = self.cache(s, int(asst.float().argmax()), T)  # prompt = everything before the first answer
            for a in range(0, T - 1, 2048):
                b = min(T - 1, a + 2048)
                h = text_backbone(self.model)(input_ids=ids[None, a:b], cache=c, use_cache=True).last_hidden_state
                nll = F.cross_entropy(self.model.lm_head(h)[0].float(), ids[a + 1:b + 1], reduction="none")
                m = asst[a + 1:b + 1]
                for key in ("all", src):
                    t = acc.setdefault(key, [0.0, 0])
                    t[0] += float(nll[m].sum())
                    t[1] += int(m.sum())
        return {k: float(np.exp(v[0] / max(1, v[1]))) for k, v in acc.items()}

    @torch.no_grad()
    def bench(self, s, L, B, n_decode=16):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        try:
            c = self.cache(s, L, L + n_decode)
            ids = torch.randint(1000, 200000, (B, L), device=self.dev)
            torch.cuda.synchronize()
            t = time.time()
            nxt = forward_chunked(self.model, ids, c, chunk=max(512, self.args.chunk // B))[:, -1].argmax(-1, keepdim=True)
            torch.cuda.synchronize()
            prefill = time.time() - t
            nxt = forward_chunked(self.model, nxt, c, chunk=1)[:, -1].argmax(-1, keepdim=True)  # warm-up
            torch.cuda.synchronize()
            t = time.time()
            for _ in range(n_decode):
                nxt = forward_chunked(self.model, nxt, c, chunk=1)[:, -1].argmax(-1, keepdim=True)
            torch.cuda.synchronize()
            dec = time.time() - t
            rep = cache_report(c)
            return {"length": L, "batch": B, "attn_kv_MB": rep["attn_kv_bytes"] / 2**20,
                    "peak_MB": (torch.cuda.max_memory_allocated() - base) / 2**20, "prefill_s": prefill,
                    "decode_ms_per_step": 1000 * dec / n_decode, "decode_tok_s": B * n_decode / dec}
        except torch.OutOfMemoryError:
            return {"length": L, "batch": B, "oom": True}
        finally:
            torch.cuda.empty_cache()

    @torch.no_grad()
    def profile(self, s, L=131072, steps=5):
        from torch.profiler import ProfilerActivity, profile

        c = self.cache(s, L, L + 16)
        nxt = forward_chunked(self.model, torch.randint(1000, 200000, (1, L), device=self.dev), c,
                              chunk=self.args.chunk)[:, -1].argmax(-1, keepdim=True)
        for _ in range(3):  # warm-up
            nxt = forward_chunked(self.model, nxt, c, chunk=1)[:, -1].argmax(-1, keepdim=True)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(steps):
                nxt = forward_chunked(self.model, nxt, c, chunk=1)[:, -1].argmax(-1, keepdim=True)
            torch.cuda.synchronize()
        ka = prof.key_averages()
        gpu = sum(e.self_device_time_total for e in ka) / steps / 1000
        attn = sum(e.self_device_time_total for e in ka if "sparse_block_attn" in e.key) / steps / 1000
        return {"gpu_ms_per_step": gpu, "attn_kernel_ms_per_step": attn,
                "table": ka.table(sort_by="self_device_time_total", row_limit=25)}

    @torch.no_grad()
    def check(self, hay):
        """1) stock model (one-shot and its own chunked prefill) vs the cache at keep 1 and 0.3, last-token logits;
        2) sparse kernel vs dense-masked reference over the last 256 positions."""
        from transformers import DynamicCache

        kl = lambda p, q: float(F.kl_div(q.log_softmax(-1), p.log_softmax(-1), log_target=True, reduction="sum"))  # noqa: E731
        rng, rows = np.random.default_rng(3), []
        for L in (8192, 32768):
            a = int(rng.integers(0, len(hay) - L))
            p = hay[a:a + L]
            ids = torch.tensor([p], device=self.dev)
            restore_attn_impl(self.model, "sdpa")
            ref = self.model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
            hf = DynamicCache(config=self.model.config)
            for i in range(0, L, self.args.chunk):
                hf_out = self.model(input_ids=ids[:, i:i + self.args.chunk], past_key_values=hf, use_cache=True,
                                    logits_to_keep=1).logits[0, -1].float()
            row = {"length": L, "hf_chunked": kl(ref, hf_out)}
            for name in ("original", "ark"):
                row[name] = kl(ref, self.last_logits(SETTINGS[name], p)[-1])
            for name in ("original", "ark"):
                outs = {}
                for be in ("mask", "sparse"):
                    set_backend(self.model, be)
                    outs[be] = self.last_logits(SETTINGS[name], p, logits_from=L - 256).log_softmax(-1)
                set_backend(self.model, "sparse")
                lp, lq = outs["mask"], outs["sparse"]
                row[f"kernel_vs_mask|{name}"] = {"kl_mean": float((lp.exp() * (lp - lq)).sum(-1).mean()),
                                                 "argmax_agree": float((lp.argmax(-1) == lq.argmax(-1)).float().mean())}
            rows.append(row)
        return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--router", required=True, help="router.pt from ark.qwen4.train, or router.safetensors")
    ap.add_argument("--settings", default="original,ark")
    ap.add_argument("--tasks", default="check,ppl,niah,ruler,longbench,hotpot,agree,math")
    ap.add_argument("--val", default="data/qwen4/val.npz")
    ap.add_argument("--haystack", default=None, help="cached FineWeb-Edu tokens (default: <out>/haystack.npy)")
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--lengths", default="8192,32768,131072", help="niah / ruler context lengths")
    ap.add_argument("--n_niah", type=int, default=8)
    ap.add_argument("--n_ruler", type=int, default=8)
    ap.add_argument("--ruler_new", type=int, default=64)
    ap.add_argument("--n_longbench", type=int, default=191)
    ap.add_argument("--longbench_max_len", type=int, default=65536)
    ap.add_argument("--n_hotpot", type=int, default=60)
    ap.add_argument("--n_agree", type=int, default=30)
    ap.add_argument("--n_math", type=int, default=12)
    ap.add_argument("--math_new", type=int, default=3072)
    ap.add_argument("--n_ppl", type=int, default=60)
    ap.add_argument("--bench", default="32768:1,8,32;131072:1,4,8,16")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="runs/q4_eval")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "results.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    res["_args"] = vars(args)

    def save():
        json.dump(res, open(path, "w"), indent=1)

    model = load_model(args.model, args.device)
    convert(model)
    load_router(model, args.router)
    tok = load_tokenizer()
    E = Evaluator(model, tok, args)
    names = args.settings.split(",")
    lengths = [int(x) for x in args.lengths.split(",")]

    hay_path = args.haystack or os.path.join(args.out, "haystack.npy")
    if not os.path.exists(hay_path):
        np.save(hay_path, np.asarray(tasks.haystack_tokens(tok, 300_000, seed=1), dtype=np.uint32))
    hay = np.load(hay_path).tolist()

    builders = {
        "niah": lambda: tasks.niah_examples(tok, hay, ["single", "multikey", "uuid"], lengths, args.n_niah),
        "ruler": lambda: tasks.ruler_examples(tok, hay, ["mk_hard", "mv", "mq", "vt"], lengths, args.n_ruler),
        "longbench": lambda: tasks.longbench_examples(tok, args.longbench_max_len, args.n_longbench),
        "hotpot": lambda: tasks.hotpot_examples(tok, hay, args.n_hotpot, 32768),
        "math": lambda: tasks.math_examples(tok, args.n_math),
        "agree": lambda: tasks.longalign_items(Sequences(args.val), tok, args.n_agree),
    }
    runners = {
        "niah": lambda s, exs: E.retrieval(s, exs, 40),
        "ruler": lambda s, exs: E.retrieval(s, exs, args.ruler_new),
        "longbench": E.longbench, "hotpot": E.hotpot, "math": E.math,
        "agree": lambda s, items: {"outputs": [E.generate(s, p, 200)[0] for p, _ in items]},
        "ppl": lambda s, _: E.ppl(s, Sequences(args.val), args.n_ppl),
        "profile": lambda s, _: E.profile(s),
        "bench": lambda s, _: [E.bench(s, int(L), int(B)) for part in args.bench.split(";")
                               for L, bs in [part.split(":")] for B in bs.split(",")],
    }

    for task in args.tasks.split(","):
        if task == "check":
            if "check" not in res:
                res["check"] = E.check(hay)
                print("check", json.dumps(res["check"]), flush=True)
                save()
            continue
        data = builders[task]() if task in builders else None
        for name in names:
            if name in res.get(task, {}):
                continue
            out = runners[task](SETTINGS[name], data)
            res.setdefault(task, {})[name] = out
            summary = {k: v for k, v in out.items() if not isinstance(v, (list, str))} if isinstance(out, dict) else out
            print(task, name, json.dumps(summary), flush=True)
            save()
        if task == "agree" and "original" in res["agree"]:
            ref = res["agree"]["original"]["outputs"]
            for name, r in res["agree"].items():
                r["rougeL_vs_reference"] = float(np.mean([tasks.rouge_l(o, a) for o, (_, a) in zip(r["outputs"], data)]))
                r["rougeL_vs_original"] = float(np.mean([tasks.rouge_l(o, b) for o, b in zip(r["outputs"], ref)]))
            save()
    restore_attn_impl(model, "sdpa")
    print("EVAL_DONE", flush=True)


if __name__ == "__main__":
    main()
