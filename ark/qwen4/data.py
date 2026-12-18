"""Router-training data for Qwen4-35B-A3B: chat-formatted sequences (Qwen4 template), 3K-16K tokens.

Mix (by sequence count): LongAlign-10k 35% | OpenThoughts3 reasoning 20% | HotpotQA + FineWeb-Edu distractors 20% |
Tulu-3 SFT 15% | synthetic key-value recall 10%. Writes <out>/{train,val}.npz with
    ids (uint32, concatenated), offsets (int64, n+1), assistant (uint8, 1 on assistant-turn tokens), source (int8)

    python -m ark.qwen4.data --n_train 1200 --n_val 100 --out data/qwen4
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import random
import string
import time
import uuid

import numpy as np
from datasets import load_dataset

SOURCES = ["longalign", "openthoughts", "hotpot", "tulu", "synthetic"]
SHARES = [0.35, 0.20, 0.20, 0.15, 0.10]


class Sequences:
    """Reads a split written by this script: sequence i is ids[offsets[i]:offsets[i + 1]]."""

    def __init__(self, path: str, seed: int = 0):
        d = np.load(path)
        self.ids, self.off, self.asst, self.src = d["ids"], d["offsets"], d["assistant"], d["source"]
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.off) - 1

    def get(self, i):
        """(token ids int64, assistant-token mask bool, source name)."""
        a, b = self.off[i], self.off[i + 1]
        return self.ids[a:b].astype(np.int64), self.asst[a:b].astype(bool), SOURCES[int(self.src[i])]

    def sample(self):
        return self.get(int(self.rng.integers(len(self))))


class Encoder:
    def __init__(self, tok, max_len: int):
        self.tok, self.max_len = tok, max_len

    def __call__(self, messages):
        out = self.tok.apply_chat_template(messages, tokenize=True, return_dict=True, return_assistant_tokens_mask=True)
        ids, mask = out["input_ids"], out["assistant_masks"]
        return (ids, mask) if len(ids) <= self.max_len else None

    def n(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def truncate(self, text: str, n_tokens: int) -> str:
        ids = self.tok(text, add_special_tokens=False)["input_ids"]
        return text if len(ids) <= n_tokens else self.tok.decode(ids[:n_tokens])


def _msgs(x):
    return ast.literal_eval(x) if isinstance(x, str) else x


def gen_longalign(enc, rng, min_len):
    for ex in load_dataset("THUDM/LongAlign-10k", split="train").shuffle(seed=rng.randrange(10**6)):
        msgs = [{"role": m["role"], "content": m["content"]} for m in _msgs(ex["messages"])]
        r = enc(msgs)
        if r is None:  # too long: keep the end of the instruction, truncate the document part of the first turn
            user = msgs[0]["content"]
            budget = enc.max_len - enc.n("".join(m["content"] for m in msgs[1:])) - 64
            head, tail = user[:-2000], user[-2000:]
            msgs[0]["content"] = enc.truncate(head, max(1000, budget - enc.n(tail))) + tail
            r = enc(msgs)
        if r is not None and len(r[0]) >= min_len:
            yield r


def gen_openthoughts(enc, rng, min_len):
    ds = load_dataset("open-thoughts/OpenThoughts3-1.2M", split="train", streaming=True).shuffle(
        seed=rng.randrange(10**6), buffer_size=5000)
    for ex in ds:
        c = _msgs(ex["conversations"])
        if len(c) != 2:
            continue
        v = c[1]["value"]
        if "<think>" not in v or "</think>" not in v:
            continue
        reasoning, answer = v.split("</think>", 1)
        msgs = [{"role": "user", "content": c[0]["value"]},
                {"role": "assistant", "reasoning_content": reasoning.replace("<think>", "").strip(),
                 "content": answer.strip()}]
        r = enc(msgs)
        if r is not None and len(r[0]) >= min_len:
            yield r


def fineweb_docs(rng):
    ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True).shuffle(
        seed=rng.randrange(10**6), buffer_size=2000)
    for ex in ds:
        if len(ex["text"]) > 800:
            yield ex["text"]


def gen_hotpot(enc, rng, min_len, docs):
    for ex in load_dataset("hotpotqa/hotpot_qa", "distractor", split="train").shuffle(seed=rng.randrange(10**6)):
        target = rng.randint(min_len + 1000, enc.max_len - 500)
        paras = [f"# {t}\n" + "".join(s) for t, s in zip(ex["context"]["title"], ex["context"]["sentences"])]
        n = sum(enc.n(p) for p in paras)
        while n < target:
            d = enc.truncate(next(docs), rng.randint(300, 1500))
            paras.append(d)
            n += enc.n(d) + 4
        rng.shuffle(paras)
        user = ("Answer the question using the documents below.\n\n" + "\n\n".join(
            f"Document {i + 1}:\n{p}" for i, p in enumerate(paras)) + f"\n\nQuestion: {ex['question']}")
        r = enc([{"role": "user", "content": user}, {"role": "assistant", "content": ex["answer"]}])
        if r is not None and len(r[0]) >= min_len:
            yield r


def gen_tulu(enc, rng, min_len):
    for ex in load_dataset("allenai/tulu-3-sft-mixture", split="train").shuffle(seed=rng.randrange(10**6)):
        msgs = [{"role": m["role"], "content": m["content"]} for m in ex["messages"]]
        r = enc(msgs)
        if r is not None and len(r[0]) >= min_len:
            yield r


_SYL = "ka lo mi nu ze ra ti vo pe sa du fi gor tam vel quin bri sol dar mek".split()


def _value(rng):
    k = rng.randrange(5)
    if k == 0:
        return str(uuid.UUID(int=rng.getrandbits(128), version=4))
    if k == 1:
        return "".join(rng.choice("0123456789abcdef") for _ in range(rng.randint(12, 40)))
    if k == 2:
        return str(rng.randint(10**5, 10**10))
    if k == 3:
        return "-".join("".join(rng.choice(string.ascii_uppercase + string.digits) for _ in range(4)) for _ in range(3))
    return " ".join(rng.choice(_SYL).capitalize() + rng.choice(_SYL) for _ in range(2))


def gen_synthetic(enc, rng, min_len, docs):
    templates = ["The registered token for {k} is {v}.", "Entry for {k}: {v}.", "{k} was issued the identifier {v}.",
                 "Note: the access code assigned to {k} is {v}.", "For {k}, use the reference {v}."]
    while True:
        stem = "".join(rng.choice(_SYL) for _ in range(2)).capitalize()
        keys = list(dict.fromkeys(f"{stem}-{rng.randint(1, 99)}" if rng.random() < 0.5 else
                                  "".join(rng.choice(_SYL) for _ in range(3)).capitalize() for _ in range(rng.randint(2, 10))))
        vals = [_value(rng) for _ in keys]
        tmpl = rng.choice(templates)
        facts = [tmpl.format(k=k, v=v) for k, v in zip(keys, vals)]
        target = rng.randint(min_len + 500, enc.max_len - 500)
        paras, n = [], 0
        while n < target:
            d = enc.truncate(next(docs), rng.randint(300, 1500))
            paras.append(d)
            n += enc.n(d)
        for f in facts:
            i = rng.randrange(len(paras))
            sents = paras[i].split(". ")
            sents.insert(rng.randrange(len(sents) + 1), f.rstrip("."))
            paras[i] = ". ".join(sents)
        asked = rng.sample(range(len(keys)), k=rng.randint(1, min(3, len(keys))))
        q = " ".join(f"What is the value recorded for {keys[i]}?" for i in asked)
        a = "\n".join(f"{keys[i]}: {vals[i]}" for i in asked)
        r = enc([{"role": "user", "content": "\n\n".join(paras) + "\n\n" + q}, {"role": "assistant", "content": a}])
        if r is not None and len(r[0]) >= min_len:
            yield r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_train", type=int, default=1200)
    ap.add_argument("--n_val", type=int, default=100)
    ap.add_argument("--max_len", type=int, default=16384)
    ap.add_argument("--min_len", type=int, default=3000)
    ap.add_argument("--tulu_min_len", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--out", default="data/qwen4")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)
    from ark.qwen4.load import load_tokenizer

    enc = Encoder(load_tokenizer(), args.max_len)
    docs = fineweb_docs(rng)
    gens = {"longalign": gen_longalign(enc, rng, args.min_len), "openthoughts": gen_openthoughts(enc, rng, args.min_len),
            "hotpot": gen_hotpot(enc, rng, args.min_len, docs), "tulu": gen_tulu(enc, rng, args.tulu_min_len),
            "synthetic": gen_synthetic(enc, rng, args.min_len, docs)}
    total = args.n_train + args.n_val
    counts = {s: round(sh * total) for s, sh in zip(SOURCES, SHARES)}
    rows = []
    for s in SOURCES:
        t0 = time.time()
        for i in range(counts[s]):
            ids, mask = next(gens[s])
            rows.append((s, ids, mask))
            if (i + 1) % args.log_every == 0 or i == 0:
                print(f"{s} {i + 1}/{counts[s]} len {len(ids)} | {time.time() - t0:.0f}s", flush=True)
    rng.shuffle(rows)
    stats = {}
    for split, part in (("val", rows[: args.n_val]), ("train", rows[args.n_val:])):
        if not part:
            continue
        lens = [len(r[1]) for r in part]
        np.savez(os.path.join(args.out, f"{split}.npz"),
                 ids=np.concatenate([np.asarray(r[1], dtype=np.uint32) for r in part]),
                 offsets=np.concatenate([[0], np.cumsum(lens)]).astype(np.int64),
                 assistant=np.concatenate([np.asarray(r[2], dtype=np.uint8) for r in part]),
                 source=np.asarray([SOURCES.index(r[0]) for r in part], dtype=np.int8))
        stats[split] = {"n": len(part), "tokens": int(sum(lens)), "mean_len": float(np.mean(lens)),
                        "by_source": {s: sum(r[0] == s for r in part) for s in SOURCES}}
    json.dump(stats | {"args": vars(args)}, open(os.path.join(args.out, "meta.json"), "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
