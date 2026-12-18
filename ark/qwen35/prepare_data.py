"""Stream FineWeb-Edu, tokenize with the Qwen3.5 tokenizer, pack into fixed-length sequences (uint32 .bin).

Example (smoke test):  python -m ark.qwen35.prepare_data --train_tokens 2e6 --val_tokens 2e5 --out data/smoke
Full run:              python -m ark.qwen35.prepare_data --train_tokens 1e8 --val_tokens 2e6 --out data/full
                       python -m ark.qwen35.prepare_data --train_tokens 1e8 --val_tokens 0 --min_doc_tokens 1024 --out data/full_long

Documents are joined with <|endoftext|>. Validation documents come first in the stream and are never
reused for training. Output: {out}/train.bin, {out}/val.bin, {out}/meta.json
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer


class PackedWriter:
    def __init__(self, path: str, seq_len: int, target: int):
        self.f = open(path, "wb") if target > 0 else None
        self.seq_len, self.target, self.buf, self.written = seq_len, target, [], 0

    @property
    def done(self) -> bool:
        return self.f is None or self.written >= self.target

    def add(self, toks: list[int]):
        self.buf.extend(toks)
        n = (len(self.buf) // self.seq_len) * self.seq_len
        n = min(n, ((self.target - self.written) // self.seq_len + 1) * self.seq_len)
        if n:
            np.asarray(self.buf[:n], dtype=np.uint32).tofile(self.f)
            self.written += n
            self.buf = self.buf[n:]

    def close(self):
        if self.f:
            self.f.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B-Base")
    ap.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    ap.add_argument("--subset", default="sample-10BT")
    ap.add_argument("--train_tokens", type=float, default=2e6)
    ap.add_argument("--val_tokens", type=float, default=2e5)
    ap.add_argument("--seq_len", type=int, default=2048)
    ap.add_argument("--min_doc_tokens", type=int, default=0)
    ap.add_argument("--skip_docs", type=int, default=0, help="skip this many documents first (disjoint slices)")
    ap.add_argument("--out", default="data/smoke")
    ap.add_argument("--batch_docs", type=int, default=256)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    eos = tok.eos_token_id
    assert tok.vocab_size < 2**32
    ds = load_dataset(args.dataset, args.subset, split="train", streaming=True).skip(args.skip_docs)

    val = PackedWriter(os.path.join(args.out, "val.bin"), args.seq_len, int(args.val_tokens))
    train = PackedWriter(os.path.join(args.out, "train.bin"), args.seq_len, int(args.train_tokens))
    n_docs = n_kept = 0
    batch = []

    def flush(batch):
        nonlocal n_kept
        for ids in tok(batch, add_special_tokens=False)["input_ids"]:
            if len(ids) < args.min_doc_tokens:
                continue
            n_kept += 1
            (val if not val.done else train).add(ids + [eos])

    for row in ds:
        n_docs += 1
        batch.append(row["text"])
        if len(batch) == args.batch_docs:
            flush(batch)
            batch = []
            print(f"\rdocs {n_docs:,}  val {val.written:,}  train {train.written:,}", end="", flush=True)
            if val.done and train.done:
                break
    if batch and not (val.done and train.done):
        flush(batch)
    val.close()
    train.close()
    print()
    meta = dict(vars(args), docs_read=n_docs, docs_kept=n_kept, eos=eos,
                train_written=train.written, val_written=val.written, dtype="uint32")
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
    # The streaming loader can leave non-daemon threads behind that block interpreter exit.
    os._exit(0)
