"""BM25 retrieval over the approved policy clauses.

Two uses:
  1. every finding cites the clause it breaks (an auditor can check it), and
  2. the second judge in the audit panel: if the flagged utterance does not
     retrieve a clause of the same category, the two judges disagree and the
     finding goes to a human instead of being auto-confirmed.

Vector retrieval would sit next to this in production. BM25 alone is used
here so the build stays dependency-free and deterministic.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = set("a an the to of and or for in on at is are be by with must not no may any "
            "as from that this it its their your you will can".split())

# crude suffix stripping so "threatening" and "threaten" meet
_SUFFIXES = ("ing", "ed", "es", "s", "ly")


def _stem(w: str) -> str:
    for suf in _SUFFIXES:
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def tokens(text: str) -> list[str]:
    return [_stem(w) for w in _TOKEN.findall(text.lower()) if w not in _STOP]


@dataclass(frozen=True)
class Clause:
    id: str
    category: str
    text: str


class PolicyIndex:
    def __init__(self, clauses: list[Clause], k1: float = 1.4, b: float = 0.75):
        self.clauses = clauses
        self.k1, self.b = k1, b
        self.docs = [Counter(tokens(c.text)) for c in clauses]
        self.lens = [sum(d.values()) for d in self.docs]
        self.avgdl = sum(self.lens) / len(self.lens)
        df = Counter(t for d in self.docs for t in d)
        n = len(clauses)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.by_id = {c.id: c for c in clauses}
        self.by_cat: dict[str, Clause] = {}
        for c in clauses:
            self.by_cat.setdefault(c.category, c)

    @classmethod
    def load(cls, path: Path) -> "PolicyIndex":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls([Clause(**r) for r in raw])

    def search(self, query: str, k: int = 3) -> list[tuple[Clause, float]]:
        q = tokens(query)
        scored = []
        for i, d in enumerate(self.docs):
            s = 0.0
            for t in q:
                f = d.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (
                        f + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avgdl))
            if s > 0:
                scored.append((self.clauses[i], s))
        scored.sort(key=lambda x: -x[1])
        return scored[:k]

    def supports(self, text: str, category: str, min_score: float = 1.5) -> tuple[bool, Clause | None]:
        """Does the utterance on its own retrieve a clause of this category?"""
        for clause, score in self.search(text, k=3):
            if clause.category == category and score >= min_score:
                return True, clause
        return False, None
