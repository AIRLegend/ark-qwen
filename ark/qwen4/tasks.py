"""Evaluation prompts and metrics for Qwen4 (all prompts use the chat template, thinking off unless stated).

    niah       single / multi-key / UUID needles in FineWeb-Edu text
    ruler      harder retrieval: 64 look-alike keys (mk_hard), multi-value (mv), multi-query (mq), variable
               tracking through 5-hop chains (vt)
    longbench  LongBench-v2 multiple choice
    hotpot     held-out HotpotQA padded with distractor text
    math       MATH-500 with thinking on
    longalign  held-out long-document conversations (prompt, reference answer)
"""
from __future__ import annotations

import random
import re
import string
import uuid

from ark.qwen4.load import chat_ids

WORDS = ("amber basin cedar delta ember falcon granite harbor iris juniper kestrel lumen meadow nimbus onyx prairie "
         "quartz raven sierra tundra violet willow yarrow zephyr atlas boreal cobalt dune echo fjord").split()



def haystack_tokens(tok, n_tokens: int, seed: int) -> list[int]:
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True).skip(2_000_000)
    ds = ds.shuffle(seed=seed, buffer_size=1000)
    out = []
    for ex in ds:
        out += tok(ex["text"] + "\n\n", add_special_tokens=False)["input_ids"]
        if len(out) >= n_tokens:
            return out


def niah_examples(tok, hay: list[int], kinds, lengths, n_per, seed=0):
    rng = random.Random(seed)
    exs = []
    for kind in kinds:
        for L in lengths:
            for i in range(n_per):
                noun, sing = ("uuids", "uuid") if kind == "uuid" else ("numbers", "number")
                n_needles = 4 if kind == "multikey" else 1
                keys = rng.sample([f"{a}-{b}" for a in WORDS for b in WORDS if a != b], n_needles)
                vals = [str(uuid.UUID(int=rng.getrandbits(128), version=4)) if kind == "uuid"
                        else str(rng.randint(1_000_000, 9_999_999)) for _ in keys]
                tgt = rng.randrange(n_needles)
                depth = (i + 0.5) / n_per
                head = (f"Some special magic {noun} are hidden within the following text. Make sure to memorize "
                        f"them. I will quiz you about the {noun} afterwards.\n")
                question = f"\nWhat is the special magic {sing} for {keys[tgt]} mentioned in the provided text?"
                prefix = f"The special magic {sing} for {keys[tgt]} mentioned in the provided text is:"
                needles = [f" One of the special magic {noun} for {k} is: {v}. " for k, v in zip(keys, vals)]
                n_fixed = len(chat_ids(tok, head + "".join(needles) + question, prefix)) + 30
                start = rng.randrange(0, len(hay) - L)
                body = tok.decode(hay[start:start + max(0, L - n_fixed)])
                depths = [rng.random() for _ in keys]
                depths[tgt] = depth
                for d, ndl in sorted(zip(depths, needles), reverse=True):  # insert deepest first
                    cut = body.rfind(". ", 0, int(d * len(body))) + 2 if d > 0 else 0
                    body = body[:cut] + ndl + body[cut:]
                ids = chat_ids(tok, head + body + question, prefix)
                ans = tok(" " + vals[tgt], add_special_tokens=False)["input_ids"]
                exs.append({"task": f"niah_{kind}", "length": L, "depth": depth, "prompt": ids, "answer": ans,
                            "value": vals[tgt]})
    return exs


LB_TEMPLATE = ("Please read the following text and answer the question below.\n\n<text>\n{context}\n</text>\n\n"
               "What is the correct answer to this question: {question}\nChoices:\n(A) {A}\n(B) {B}\n(C) {C}\n(D) {D}\n\n"
               "Format your response as follows: \"The correct answer is (insert answer here)\".")


def longbench_examples(tok, max_len, n, seed=0):
    from datasets import load_dataset
    ds = load_dataset("zai-org/LongBench-v2", split="train")
    rows = []
    for ex in ds:
        user = LB_TEMPLATE.format(context=ex["context"], question=ex["question"], A=ex["choice_A"], B=ex["choice_B"],
                                  C=ex["choice_C"], D=ex["choice_D"])
        if len(user) > max_len * 6:  # cheap pre-filter before tokenizing
            continue
        ids = chat_ids(tok, user, "The correct answer is (")
        if len(ids) <= max_len:
            rows.append({"task": "longbench", "length": len(ids), "prompt": ids, "label": ex["answer"],
                         "difficulty": ex["difficulty"], "domain": ex["domain"], "id": ex["_id"]})
    random.Random(seed).shuffle(rows)
    return sorted(rows[:n], key=lambda r: r["length"])



def _insert(body: str, items):
    """items: (depth in [0, 1], sentence). Cut points are computed on the original text (sentence boundaries), so
    sentences keep their depth order."""
    cuts = []
    for d, sent in items:
        cut = body.rfind(". ", 0, int(d * len(body))) + 2 if d > 0 else 0
        cuts.append((max(cut, 0), d, sent))
    cuts.sort(key=lambda x: (x[0], x[1]))
    out, prev = [], 0
    for cut, _, sent in cuts:
        out.append(body[prev:cut])
        out.append(sent + " ")
        prev = cut
    out.append(body[prev:])
    return "".join(out)


def _fill(tok, hay, rng, n_tokens):
    start = rng.randrange(0, len(hay) - n_tokens)
    return tok.decode(hay[start:start + n_tokens])


def ruler_examples(tok, hay, kinds, lengths, n_per, seed=0):
    rng = random.Random(seed)
    head = "Some special magic {noun} are hidden within the following text. Make sure to memorize them. I will quiz you about the {noun} afterwards.\n"
    exs = []
    for kind in kinds:
        for L in lengths:
            for i in range(n_per):
                depth = (i + 0.5) / n_per
                if kind == "mk_hard":  # 64 look-alike keys, UUID values
                    stem = "-".join(rng.sample(WORDS, 2))
                    nums = rng.sample(range(1000, 9999), 64)
                    keys = [f"{stem}-{x}" for x in nums]
                    vals = [str(uuid.UUID(int=rng.getrandbits(128), version=4)) for _ in keys]
                    t = rng.randrange(64)
                    items = [(rng.random() if j != t else depth, f"One of the special magic uuids for {k} is: {v}.")
                             for j, (k, v) in enumerate(zip(keys, vals))]
                    user_head = head.format(noun="uuids")
                    q = f"\nWhat is the special magic uuid for {keys[t]} mentioned in the provided text?"
                    prefix = f"The special magic uuid for {keys[t]} mentioned in the provided text is:"
                    answers = [vals[t]]
                elif kind == "mv":  # one key, 4 values, plus 8 distractor needles
                    keys = rng.sample([f"{a}-{b}" for a in WORDS for b in WORDS if a != b], 9)
                    vals = [str(rng.randint(1_000_000, 9_999_999)) for _ in range(12)]
                    items = [((depth + j * 0.23) % 1.0, f"One of the special magic numbers for {keys[0]} is: {vals[j]}.")
                             for j in range(4)]
                    items += [(rng.random(), f"One of the special magic numbers for {keys[j - 3]} is: {vals[j]}.")
                              for j in range(4, 12)]
                    user_head = head.format(noun="numbers")
                    q = f"\nWhat are all the special magic numbers for {keys[0]} mentioned in the provided text?"
                    prefix = f"The special magic numbers for {keys[0]} mentioned in the provided text are:"
                    answers = vals[:4]
                elif kind == "mq":  # 16 needles, ask 4 keys at once
                    keys = rng.sample([f"{a}-{b}" for a in WORDS for b in WORDS if a != b], 16)
                    vals = [str(rng.randint(1_000_000, 9_999_999)) for _ in keys]
                    items = [(rng.random(), f"One of the special magic numbers for {k} is: {v}.") for k, v in zip(keys, vals)]
                    asked = rng.sample(range(16), 4)
                    items[asked[0]] = (depth, items[asked[0]][1])
                    names = ", ".join(keys[a] for a in asked[:3]) + f" and {keys[asked[3]]}"
                    user_head = head.format(noun="numbers")
                    q = f"\nWhat are the special magic numbers for {names} mentioned in the provided text?"
                    prefix = f"The special magic numbers for {names} mentioned in the provided text are:"
                    answers = [vals[a] for a in asked]
                elif kind == "vt":  # variable tracking: 1 target chain + 3 distractor chains, 5 hops each
                    names = ["".join(rng.choice(string.ascii_uppercase) for _ in range(5)) for _ in range(20)]
                    values = rng.sample(range(10000, 99999), 4)
                    items = []
                    for c in range(4):
                        ch = names[5 * c:5 * c + 5]
                        ds = sorted(rng.random() for _ in range(5)) if c else sorted(
                            [depth * 0.5] + [depth * 0.5 + (1 - depth * 0.5) * rng.random() for _ in range(4)])
                        items.append((ds[0], f"VAR {ch[0]} = {values[c]}."))
                        items += [(ds[h], f"VAR {ch[h]} = VAR {ch[h - 1]}.") for h in range(1, 5)]
                    user_head = "Memorize and track the chain(s) of variable assignment hidden in the following text.\n"
                    q = f"\nFind all variables that are assigned the value {values[0]} in the text above."
                    prefix = (f"Answer: According to the chain(s) of variable assignment in the text above, 5 variables "
                              f"are assigned the value {values[0]}, they are:")
                    answers = names[:5]
                n_fixed = len(chat_ids(tok, user_head + " ".join(s for _, s in items) + q, prefix)) + 30
                body = _insert(_fill(tok, hay, rng, max(0, L - n_fixed)), items)
                exs.append({"task": kind, "length": L, "depth": depth, "answers": answers,
                            "prompt": chat_ids(tok, user_head + body + q, prefix)})
    return exs



def _norm(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def em_f1(pred, gold):
    p, g = _norm(pred).split(), _norm(gold).split()
    common = sum(min(p.count(w), g.count(w)) for w in set(g))
    f1 = 0.0 if common == 0 else 2 * common / (len(p) + len(g))
    return float(_norm(pred) == _norm(gold)), f1


def rouge_l(a, b):
    x, y = a.split(), b.split()
    if not x or not y:
        return 0.0
    dp = [0] * (len(y) + 1)
    for xi in x:
        prev = 0
        for j, yj in enumerate(y):
            cur = dp[j + 1]
            dp[j + 1] = prev + 1 if xi == yj else max(dp[j + 1], dp[j])
            prev = cur
    lcs = dp[-1]
    if lcs == 0:
        return 0.0
    p, r = lcs / len(x), lcs / len(y)
    return 2 * p * r / (p + r)


def hotpot_examples(tok, hay, n, target_len, seed=0):
    from datasets import load_dataset
    rng = random.Random(seed)
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation").shuffle(seed=seed).select(range(n))
    exs = []
    for ex in ds:
        paras = [f"# {t}\n" + "".join(s) for t, s in zip(ex["context"]["title"], ex["context"]["sentences"])]
        n_tok = sum(len(tok(p, add_special_tokens=False)["input_ids"]) for p in paras)
        while n_tok < target_len - 300:
            k = rng.randint(300, 1200)
            paras.append(_fill(tok, hay, rng, k))
            n_tok += k
        rng.shuffle(paras)
        user = ("Answer the question using the documents below.\n\n" + "\n\n".join(
            f"Document {i + 1}:\n{p}" for i, p in enumerate(paras)) + f"\n\nQuestion: {ex['question']}\n"
            "Answer with a short phrase only.")
        exs.append({"prompt": chat_ids(tok, user, ""), "answer": ex["answer"], "id": ex["id"]})
    return exs


def boxed(text):
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + 7, 1
    while j < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        j += 1
    return text[i + 7:j - 1]


def math_norm(s):
    s = (s or "").replace("\\left", "").replace("\\right", "").replace("dfrac", "frac").replace("tfrac", "frac")
    s = s.replace("\\!", "").replace("\\,", "").replace("$", "").replace("^\\circ", "").replace("^{\\circ}", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    return s.replace(" ", "").rstrip(".").lower()




def math_examples(tok, n, min_level=1, max_level=3, system="Reasoning effort is set to low.", seed=0):
    from datasets import load_dataset

    ds = [x for x in load_dataset("HuggingFaceH4/MATH-500", split="test") if min_level <= x["level"] <= max_level]
    random.Random(seed).shuffle(ds)
    return [{"id": x["unique_id"], "level": x["level"], "answer": x["answer"],
             "prompt": chat_ids(tok, f"{x['problem']}\nPlease reason step by step, and put your final answer within "
                                     "\\boxed{}.", system=system, think=True)} for x in ds[:n]]


def longalign_items(seqs, tok, n):
    """(prompt ids, reference answer) for the first n held-out LongAlign conversations of a Sequences split."""
    items = []
    for i in range(len(seqs)):
        ids, asst, src = seqs.get(i)
        if src == "longalign":
            items.append((ids[: int(asst.argmax())].tolist(), tok.decode(ids[asst])))
        if len(items) == n:
            break
    return items
