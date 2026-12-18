"""Synthetic key-value retrieval sequences for stage 1.

Web text rarely asks a model to recall an exact string from far back, so the router's KL target almost never
rewards keeping such tokens. Mixing in sequences where it does teaches the router *what kind* of token later
queries need exactly (codes, numbers, names right after a key).

Formats are deliberately disjoint from the evaluation's NIAH prompts ("special magic number/uuid ... is:"),
so NIAH accuracy measures generalisation, not template matching.

Each sequence: filler text (FineWeb-Edu tokens) with k key-value facts inserted in the first ~75%, then a query
block that asks for some of them. Returns the token ids and the query positions whose next-token prediction
needs a retained fact (fed to the router's KL loss).
"""

from __future__ import annotations

import random
import string

import numpy as np

FACT_TEMPLATES = [
    "The access code for {k} is {v}.",
    "Note that {k} is filed under {v}.",
    "{k} = {v}",
    "Record {k}: {v}.",
    "We assigned {v} to {k}.",
    "Remember: {k} -> {v}.",
]
QUERY_TEMPLATES = [
    "Q: What is the access code for {k}? A: {v}",
    "Lookup {k}. Result: {v}",
    "{k} = {v}",
    "The value stored for {k} was {v}",
]
SYLLABLES = "ka lo mi nu ze ra ti vo pe sa du fi gor tam vel quin bri sol dar mek".split()


def _key(rng: random.Random) -> str:
    return "".join(rng.choice(SYLLABLES) for _ in range(rng.randint(2, 3))).capitalize() + str(rng.randint(10, 99))


def _value(rng: random.Random) -> str:
    kind = rng.randrange(4)
    if kind == 0:
        return str(rng.randint(10 ** 3, 10 ** rng.randint(4, 9)))
    if kind == 1:
        return "".join(rng.choice("0123456789abcdef") for _ in range(rng.randint(6, 24)))
    if kind == 2:
        return "-".join("".join(rng.choice(string.ascii_uppercase) for _ in range(3)) for _ in range(2))
    return " ".join(rng.choice(SYLLABLES).capitalize() + rng.choice(SYLLABLES) for _ in range(2))


class SyntheticRetrieval:
    def __init__(self, tok, filler: np.ndarray, seq_len: int, eos_id: int, seed: int = 0):
        self.tok, self.seq_len, self.rng = tok, seq_len, random.Random(seed)
        self.filler = filler[filler != eos_id]

    def enc(self, s: str) -> list[int]:
        return self.tok(s, add_special_tokens=False)["input_ids"]

    def sample(self) -> tuple[np.ndarray, list[int]]:
        rng = self.rng
        n = rng.randint(4, 16)
        keys = list(dict.fromkeys(_key(rng) for _ in range(n)))
        vals = [_value(rng) for _ in keys]
        facts = [self.enc(" " + rng.choice(FACT_TEMPLATES).format(k=k, v=v) + " ") for k, v in zip(keys, vals)]

        # Query block: ask for a random subset; remember where each answer starts.
        query_ids, answer_spans = self.enc("\n\n"), []
        for i in rng.sample(range(len(keys)), k=min(len(keys), rng.randint(2, 6))):
            tmpl = rng.choice(QUERY_TEMPLATES)
            pre, _ = tmpl.split("{v}")
            # Value always follows a space, exactly as in the facts, so the answer tokens are identical copies.
            prefix = self.enc(pre.rstrip().format(k=keys[i]))
            ans = self.enc(" " + vals[i])
            answer_spans.append((len(query_ids) + len(prefix), len(ans)))
            query_ids += prefix + ans + self.enc("\n")

        n_fill = self.seq_len - len(query_ids) - sum(map(len, facts))
        if n_fill < 64:  # too many / too long facts for this length: retry smaller
            return self.sample()
        start = rng.randint(0, len(self.filler) - n_fill - 1)
        fill = self.filler[start : start + n_fill].tolist()

        # Facts at sorted random positions in the first 75% of the filler.
        cut = sorted(rng.randint(0, int(0.75 * n_fill)) for _ in facts)
        body, last = [], 0
        for pos, f in zip(cut, facts):
            body += fill[last:pos] + f
            last = pos
        body += fill[last:]
        ids = body + query_ids
        assert len(ids) == self.seq_len, (len(ids), self.seq_len)

        q0 = len(body)
        # Position t predicts token t+1: the queries that need a fact are the ones predicting answer tokens.
        positions = [q0 + s - 1 + j for s, a in answer_spans for j in range(a)]
        return np.asarray(ids, dtype=np.int64), positions


# ------------------------------------------------------------------ hard retrieval: look-alike facts, long strings
# Targets the two needle variants the compressed cache loses most on: several facts sharing one template (only the
# key differs, so the router must keep every value, not "the" fact) and long random identifiers (dozens of tokens,
# every one of which must survive). Templates differ from the eval's "special magic ... is:" wording; identifier
# shapes are random group layouts of hex / base62 / digits, of which the 8-4-4-4-12 layout is one case among many.

HARD_TEMPLATES = [
    "The registered token for {k} is {v}.",
    "Entry for {k}: {v}.",
    "{k} was issued the identifier {v}.",
    "Log line: user={k} key={v}",
    "For {k}, use the reference {v} when contacting support.",
    "Serial assigned to {k}: {v}",
]
HARD_QUERIES = [
    "Which identifier was given to {k}? {v}",
    "Reference for {k}: {v}",
    "Look up {k}. The value is {v}",
    "Q: What is the token for {k}? A: {v}",
]
_HEX, _B62 = "0123456789abcdef", string.ascii_letters + string.digits


def _long_value(rng: random.Random) -> str:
    kind = rng.randrange(5)
    if kind == 0:  # hyphenated hex groups (uuid-like shapes among others)
        return "-".join("".join(rng.choice(_HEX) for _ in range(rng.randint(3, 12))) for _ in range(rng.randint(2, 6)))
    if kind == 1:  # long hex digest
        return "".join(rng.choice(_HEX) for _ in range(rng.randint(24, 48)))
    if kind == 2:  # base62 api-key style, optional prefix
        return rng.choice(["", "sk_", "key-", "tok_", "id."]) + "".join(rng.choice(_B62) for _ in range(rng.randint(16, 40)))
    if kind == 3:  # long digit string, optionally grouped
        sep = rng.choice(["", " ", "-"])
        return sep.join(str(rng.randint(1000, 9999)) for _ in range(rng.randint(3, 7)))
    return "-".join("".join(rng.choice(string.ascii_uppercase + string.digits) for _ in range(rng.randint(4, 6)))
                    for _ in range(rng.randint(3, 5)))


def _lookalike_keys(rng: random.Random, n: int) -> list[str]:
    """Keys that differ only slightly: shared stem + varying suffix, or shared shape."""
    style = rng.randrange(3)
    stem = "".join(rng.choice(SYLLABLES) for _ in range(2)).capitalize()
    keys = set()
    while len(keys) < n:
        if style == 0:
            keys.add(f"{stem}-{rng.randint(1, 99)}")
        elif style == 1:
            keys.add(f"{stem} {rng.choice(SYLLABLES).capitalize()}{rng.choice(SYLLABLES)}")
        else:
            keys.add(_key(rng))
    return list(keys)


class SyntheticHardRetrieval(SyntheticRetrieval):
    def __init__(self, tok, filler: np.ndarray, seq_len: int, eos_id: int, seed: int = 0):
        super().__init__(tok, filler, seq_len, eos_id, seed)
        self.rng = random.Random(seed + 29)

    def sample(self) -> tuple[np.ndarray, list[int]]:
        rng = self.rng
        keys = _lookalike_keys(rng, rng.randint(3, 10))
        vals = [_long_value(rng) if rng.random() < 0.7 else str(rng.randint(10 ** 5, 10 ** 9)) for _ in keys]
        tmpl = rng.choice(HARD_TEMPLATES)  # one template for all facts: they differ only in key and value
        facts = [self.enc(" " + tmpl.format(k=k, v=v) + " ") for k, v in zip(keys, vals)]
        qt = rng.choice(HARD_QUERIES)
        pre_t = qt.split("{v}")[0].rstrip()
        query_ids, answer_spans = self.enc("\n\n"), []
        for i in rng.sample(range(len(keys)), k=rng.randint(1, min(3, len(keys)))):
            prefix = self.enc(pre_t.format(k=keys[i]))
            ans = self.enc(" " + vals[i])
            answer_spans.append((len(query_ids) + len(prefix), len(ans)))
            query_ids += prefix + ans + self.enc("\n")
        n_fill = self.seq_len - len(query_ids) - sum(map(len, facts))
        if n_fill < 64:
            return self.sample()
        start = rng.randint(0, len(self.filler) - n_fill - 1)
        fill = self.filler[start:start + n_fill].tolist()
        cut = sorted(rng.randint(0, int(0.9 * n_fill)) for _ in facts)
        body, last = [], 0
        for pos, f in zip(cut, facts):
            body += fill[last:pos] + f
            last = pos
        body += fill[last:]
        ids = body + query_ids
        assert len(ids) == self.seq_len, (len(ids), self.seq_len)
        q0 = len(body)
        positions = [q0 + s - 1 + j for s, a in answer_spans for j in range(a)]
        return np.asarray(ids, dtype=np.int64), positions


# ------------------------------------------------------------------ structured records
# Semi-structured "entity page" documents: one entity's attribute: value fields scattered through boilerplate and
# filler text, then a question about one attribute. Generic, template-generated (no SWDE/FDA text), so the eval
# stays held out; it teaches the router that values sitting after a field name are worth keeping.

_WORDS = ("amber basin cedar delta ember falcon granite harbor iris juniper kestrel lumen meadow nimbus onyx "
          "prairie quartz raven sierra tundra umber violet willow xenon yarrow zephyr atlas boreal cobalt dune "
          "echo fjord glacier heron indigo jade karst lagoon mesa nova orchid pine quill ridge saffron thistle").split()
_CATS = ("Class I|Class II|Class III|Feature|Documentary|Thriller|Drama|Comedy|Hardcover|Paperback|Sedan|SUV|"
         "Laptop|Tablet|Full-time|Part-time|Contract|Residential|Commercial|Approved|Pending|Withdrawn|"
         "Manual|Automatic|Organic|Imported").split("|")
_COUNTRIES = "USA|Canada|France|Japan|Brazil|India|Kenya|Norway|Chile|Spain|Vietnam|Poland|Egypt|Peru".split("|")
_UNITS = ["minutes", "pages", "mg", "kg", "mm", "GB", "hp", "sq ft", "mL", "watts"]


def _name(rng):
    return " ".join(rng.choice(SYLLABLES).capitalize() + rng.choice(SYLLABLES) + rng.choice(["", "n", "s", "r"])
                    for _ in range(rng.randint(2, 3)))


def _title(rng):
    return " ".join(w.capitalize() for w in rng.sample(_WORDS, rng.randint(1, 4)))


def _code(rng):
    letters = "".join(rng.choice(string.ascii_uppercase) for _ in range(rng.randint(1, 3)))
    return letters + str(rng.randint(10 ** 3, 10 ** rng.randint(4, 7)))


def _date(rng):
    months = "January February March April May June July August September October November December".split()
    return f"{rng.choice(months)} {rng.randint(1, 28)}, {rng.randint(1950, 2025)}"


_FIELDS = {
    "director": _name, "author": _name, "manufacturer": lambda r: _title(r) + " " + r.choice(["Inc.", "Co.", "Ltd.", "Labs"]),
    "applicant": lambda r: _title(r) + " " + r.choice(["Corporation", "Medical", "Systems", "GmbH"]),
    "publisher": lambda r: _title(r) + " Press", "brand": _title, "model": _code, "product code": _code,
    "submission number": _code, "isbn": lambda r: "978" + str(r.randint(10 ** 9, 10 ** 10 - 1)),
    "year": lambda r: str(r.randint(1950, 2025)), "release date": _date, "decision date": _date,
    "price": lambda r: f"${r.randint(5, 2000)}.{r.randint(0, 99):02d}", "phone": lambda r: f"({r.randint(200, 999)}) {r.randint(200, 999)}-{r.randint(1000, 9999)}",
    "country": lambda r: r.choice(_COUNTRIES), "category": lambda r: r.choice(_CATS), "classification": lambda r: r.choice(_CATS),
    "genre": lambda r: r.choice(_CATS), "run time": lambda r: f"{r.randint(60, 200)} minutes",
    "weight": lambda r: f"{r.randint(1, 900)} {r.choice(_UNITS)}", "capacity": lambda r: f"{r.randint(1, 900)} {r.choice(_UNITS)}",
    "location": lambda r: f"{_title(r)}, {r.choice(_COUNTRIES)}", "company": lambda r: _title(r) + " Group",
    "salary": lambda r: f"${r.randint(30, 250)},000", "team": _title, "position": lambda r: r.choice(
        ["Guard", "Forward", "Center", "Pitcher", "Goalkeeper", "Defender", "Midfielder"]),
    "height": lambda r: f"{r.randint(5, 7)}-{r.randint(0, 11)}", "college": lambda r: _title(r) + " University",
    "address": lambda r: f"{r.randint(1, 9999)} {_title(r)} Street", "mpaa rating": lambda r: r.choice(["G", "PG", "PG-13", "R"]),
    "regulation number": lambda r: f"21 CFR {r.randint(800, 899)}.{r.randint(1000, 9999)}", "panel": _title,
    "engine": lambda r: f"{r.randint(1, 6)}.{r.randint(0, 9)}L {r.choice(['V6', 'V8', 'I4', 'Hybrid'])}",
    "fuel economy": lambda r: f"{r.randint(15, 60)} mpg", "language": lambda r: r.choice(
        ["English", "French", "Spanish", "Japanese", "Hindi", "Portuguese"]),
}
_SEPS = [": ", " : ", " - ", "\t", " | "]
_LINE = ["{f}{sep}{v}\n", "<tr><td>{f}</td><td>{v}</td></tr>\n", "<li><b>{f}</b>{sep}{v}</li>\n", "{f}{sep}{v}; ",
         "{n}. {f}{sep}{v} "]
_QUERY = ["\n\n{f}:", "\n\nSummary of the record above.\n{f}:", "\n\nQ: What is the {f}? A:", "\n\n{F}:",
          "\n\nFrom the page above, {f}:"]
_BOILER = ["home | about | contact | search", "Click here for more details", "Terms & Conditions | Privacy Policy",
           "Share this page", "Back to top", "All rights reserved.", "Related items", "Sign in | Register",
           "Overview Details Specifications Reviews", "Print this page"]


class SyntheticRecords:
    """One entity page: title, field: value lines (some grouped, some scattered), boilerplate + filler, then a
    query for one field. Returns (ids, answer-predicting positions)."""

    def __init__(self, tok, filler: np.ndarray, seq_len: int, eos_id: int, seed: int = 0):
        self.tok, self.seq_len, self.rng = tok, seq_len, random.Random(seed + 17)
        self.filler = filler[filler != eos_id]

    def enc(self, s: str) -> list[int]:
        return self.tok(s, add_special_tokens=False)["input_ids"]

    def sample(self) -> tuple[np.ndarray, list[int]]:
        rng = self.rng
        fields = rng.sample(list(_FIELDS), rng.randint(5, 14))
        vals = {f: _FIELDS[f](rng) for f in fields}
        cap = rng.random() < 0.5
        fmt = lambda f: f.title() if cap else f.capitalize()  # noqa: E731
        sep, line = rng.choice(_SEPS), rng.choice(_LINE)
        # Fields in 1-3 blocks; blocks and boilerplate go at random points of the filler.
        order = fields[:]
        rng.shuffle(order)
        n_blocks = rng.randint(1, 3)
        cuts = sorted(rng.sample(range(1, len(order)), n_blocks - 1)) if n_blocks > 1 else []
        blocks, prev = [], 0
        for c in cuts + [len(order)]:
            blocks.append(order[prev:c])
            prev = c
        pieces = [self.enc(f" {_title(rng)} {rng.choice(['Details', 'Facts', 'Specifications', 'Summary', 'Profile'])} "
                           f"{rng.choice(_BOILER)}\n")]
        segs = []  # (ids, is_block)
        for b in blocks:
            txt = "".join(line.format(f=fmt(f), sep=sep, v=vals[f], n=i + 1) for i, f in enumerate(b))
            segs.append(self.enc(txt))
        for _ in range(rng.randint(2, 6)):
            segs.append(self.enc(" " + rng.choice(_BOILER) + " "))
        target = rng.choice(fields)
        q = rng.choice(_QUERY)
        query = self.enc(q.format(f=target if rng.random() < 0.6 else fmt(target), F=target.upper()))
        ans = self.enc(" " + vals[target])
        tail = query + ans
        n_fill = self.seq_len - len(pieces[0]) - sum(map(len, segs)) - len(tail)
        if n_fill < 64:
            return self.sample()
        start = rng.randint(0, len(self.filler) - n_fill - 1)
        fill = self.filler[start:start + n_fill].tolist()
        # Segments at random points in the first 85% of the filler, in random order.
        rng.shuffle(segs)
        cut = sorted(rng.randint(0, int(0.85 * n_fill)) for _ in segs)
        body, last = pieces[0][:], 0
        for pos, sgm in zip(cut, segs):
            body += fill[last:pos] + sgm
            last = pos
        body += fill[last:]
        ids = body + tail
        assert len(ids) == self.seq_len, (len(ids), self.seq_len)
        a0 = len(body) + len(query)
        return np.asarray(ids, dtype=np.int64), [a0 - 1 + j for j in range(len(ans))]


class MixedBatches:
    """Packed FineWeb rows with a share replaced by synthetic retrieval sequences.

    __call__ returns (ids [B, T], extra_query_positions [B, m], n_synthetic): the extra router-loss queries are
    answer positions for synthetic rows and uniform positions for the others."""

    def __init__(self, data, tok, seq_len: int, batch: int, synthetic_frac: float, n_answer_queries: int, seed: int = 0,
                 record_frac: float = 0.0, hard_frac: float = 0.0):
        self.data, self.seq_len, self.batch = data, seq_len, batch
        self.frac, self.m, self.record_frac, self.hard_frac = synthetic_frac, n_answer_queries, record_frac, hard_frac
        self.rng = np.random.default_rng(seed + 1)
        self.synth = self.records = self.hard = None
        filler = np.asarray(data.data[: min(len(data), 2000)]).reshape(-1)
        if synthetic_frac > 0:
            self.synth = SyntheticRetrieval(tok, filler, seq_len, tok.eos_token_id, seed=seed)
        if record_frac > 0:
            self.records = SyntheticRecords(tok, filler, seq_len, tok.eos_token_id, seed=seed)
        if hard_frac > 0:
            self.hard = SyntheticHardRetrieval(tok, filler, seq_len, tok.eos_token_id, seed=seed)

    def __call__(self):
        import torch

        ids = self.data.random_batch(self.batch)
        extra = torch.from_numpy(self.rng.integers(0, self.seq_len, size=(self.batch, max(self.m, 1))))
        n_syn = 0
        for b in range(self.batch):
            u = self.rng.random()
            gen = (self.synth if u < self.frac else
                   self.records if u < self.frac + self.record_frac else
                   self.hard if u < self.frac + self.record_frac + self.hard_frac else None)
            if gen is not None:
                seq, pos = gen.sample()
                ids[b] = torch.from_numpy(seq)
                extra[b] = torch.from_numpy(self.rng.choice(pos, size=extra.shape[1], replace=True))
                n_syn += 1
        return ids, (extra if self.m > 0 else None), n_syn
