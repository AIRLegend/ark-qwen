"""Retrieval tasks scored by greedy match: one forward pass over prompt + gold answer; an example is correct iff
the argmax prediction equals every gold answer token. This is exactly "greedy decoding emits the answer", so it
is a lower bound on lm-eval's `contains` metric, and it needs no KV cache (Ark has none yet).

NIAH (RULER-style, base-model prompt):
  single_noise   number needle in repeated filler sentences
  single_essay   number needle in FineWeb-Edu text
  uuid_essay     UUID needle in FineWeb-Edu text
  multikey_essay 4 number needles with different keys; ask for one
Recall (Hazy Research Based suite, as in the Ark paper): swde, fda, squad.
"""

from __future__ import annotations

import random
import uuid
from dataclasses import dataclass

import numpy as np
import torch

NOISE = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
WORDS = (
    "apple river candle mountain silver garden falcon harbor marble violet copper meadow lantern thunder "
    "orchid canyon pepper glacier saddle compass velvet anchor juniper crystal willow ember quartz tundra "
    "harvest beacon cobalt prairie dolphin saffron granite lagoon cedar comet maple raven topaz walnut "
    "summit breeze pebble cactus kettle ivory lotus nectar orbit pioneer quiver rustic sapphire timber "
    "umbrella vessel whistle yonder zephyr bramble cinder drift fable glimmer hollow island jasper"
).split()

NIAH_KINDS = ("single_noise", "single_essay", "uuid_essay", "multikey_essay")
RECALL_TASKS = ("swde", "fda", "squad")


@dataclass
class Example:
    task: str
    prompt_ids: list[int]
    answer_ids: list[int]
    meta: dict


def _enc(tok, text: str) -> list[int]:
    return tok(text, add_special_tokens=False)["input_ids"]


class NIAHBuilder:
    def __init__(self, tok, essay_tokens: np.ndarray, eos_id: int, seed: int = 0):
        self.tok = tok
        self.essay = essay_tokens[essay_tokens != eos_id].astype(np.int64)
        self.noise = _enc(tok, NOISE)
        self.rng = random.Random(seed)

    def _value(self, kind: str) -> str:
        if kind == "uuid_essay":
            return str(uuid.UUID(int=self.rng.getrandbits(128), version=4))
        return str(self.rng.randint(1_000_000, 9_999_999))

    def _haystack(self, kind: str, n: int) -> list[int]:
        if kind == "single_noise":
            reps = n // len(self.noise) + 1
            return (self.noise * reps)[:n]
        start = self.rng.randint(0, len(self.essay) - n - 1)
        return self.essay[start : start + n].tolist()

    def example(self, kind: str, length: int, depth: float) -> Example:
        noun, sing = ("uuids", "uuid") if kind == "uuid_essay" else ("numbers", "number")
        n_needles = 4 if kind == "multikey_essay" else 1
        keys = []
        while len(keys) < n_needles:
            k = f"{self.rng.choice(WORDS)}-{self.rng.choice(WORDS)}"
            if k not in keys:
                keys.append(k)
        values = [self._value(kind) for _ in keys]
        target = self.rng.randrange(n_needles)

        prefix = _enc(self.tok, f"Some special magic {noun} are hidden within the following text. "
                                f"Make sure to memorize it. I will quiz you about the {noun} afterwards.\n")
        needles = [_enc(self.tok, f" One of the special magic {noun} for {k} is: {v}. ") for k, v in zip(keys, values)]
        question = _enc(self.tok, f"\nWhat is the special magic {sing} for {keys[target]} mentioned in the provided "
                                  f"text? The special magic {sing} for {keys[target]} mentioned in the provided text is:")
        answer = _enc(self.tok, f" {values[target]}")
        n_hay = length - len(prefix) - len(question) - len(answer) - sum(map(len, needles))
        hay = self._haystack(kind, n_hay)

        # Target needle at the requested depth; distractors at random depths.
        depths = [self.rng.random() for _ in needles]
        depths[target] = depth
        order = sorted(range(n_needles), key=lambda i: depths[i])
        # Snap insertion points to sentence ends (token ending in '.', '!', '?' or a newline), like RULER.
        toks = self.tok.convert_ids_to_tokens(hay)
        ends = [j + 1 for j, t in enumerate(toks) if t.endswith((".", "!", "?", "Ċ"))] or [0]
        ends_arr = np.asarray(ends)
        body, last, spans = [], 0, {}
        for i in order:
            want = int(depths[i] * len(hay))
            pos = int(ends_arr[np.abs(ends_arr - want).argmin()]) if 0 < want < len(hay) else want
            pos = max(pos, last)
            body += hay[last:pos]
            spans[i] = (len(prefix) + len(body), len(prefix) + len(body) + len(needles[i]))
            body += needles[i]
            last = pos
        body += hay[last:]
        # needle_span: [start, end) token positions of the target needle sentence in prompt_ids.
        return Example(f"niah_{kind}", prefix + body + question, answer,
                       {"length": length, "depth": depth, "kind": kind, "needle_span": spans[target]})

    def suite(self, kinds, lengths, n_per: int) -> list[Example]:
        out = []
        for kind in kinds:
            for L in lengths:
                for i in range(n_per):
                    out.append(self.example(kind, L, depth=i / max(1, n_per - 1)))
        return out


def recall_examples(tok, name: str, n: int, max_len: int, seed: int = 0) -> list[Example]:
    from datasets import load_dataset

    ds = load_dataset(f"hazyresearch/based-{name}", split="validation").shuffle(seed=seed)
    out = []
    for doc in ds.select(range(min(n, len(ds)))):
        prompt = _enc(tok, doc["text"].strip())
        truncated = len(prompt) > max_len
        prompt = prompt[-max_len:]  # keep the end: it holds the query
        out.append(Example(name, prompt, _enc(tok, " " + doc["value"].strip()),
                           {"len": len(prompt), "truncated": truncated}))
    return out


@torch.no_grad()
def greedy_match(model, ex: Example, device) -> tuple[bool, float]:
    ids = torch.tensor([ex.prompt_ids + ex.answer_ids], device=device)
    P, A = len(ex.prompt_ids), len(ex.answer_ids)
    logits = model(input_ids=ids, use_cache=False).logits[0, P - 1 : P - 1 + A]
    pred = logits.argmax(-1).tolist()
    hits = [p == a for p, a in zip(pred, ex.answer_ids)]
    return all(hits), sum(hits) / A
