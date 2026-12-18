"""Tokenising and the BM25 index."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Sequence

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the to was were "
    "will with this these those not no but if then than so such into about over under".split()
)


def tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class BM25:
    """Okapi BM25 over an in-memory inverted index."""

    def __init__(self, ids: Sequence[str], texts: Sequence[str], k1: float = 1.2, b: float = 0.75):
        if len(ids) != len(texts):
            raise ValueError("ids and texts must be the same length")
        self.ids, self.k1, self.b = list(ids), k1, b
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths = []
        for i, text in enumerate(texts):
            counts = Counter(tokens(text))
            lengths.append(sum(counts.values()))
            for term, tf in counts.items():
                self._postings[term].append((i, tf))
        self._len = np.array(lengths, dtype=np.float64)
        self._avg = float(self._len.mean()) if len(self._len) else 0.0
        n = len(self.ids)
        self._idf = {
            term: math.log(1.0 + (n - len(p) + 0.5) / (len(p) + 0.5))
            for term, p in self._postings.items()
        }

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        scores = np.zeros(len(self.ids))
        for term in set(tokens(query)):
            for doc, tf in self._postings.get(term, ()):
                norm = 1.0 - self.b + self.b * self._len[doc] / (self._avg or 1.0)
                scores[doc] += self._idf[term] * tf * (self.k1 + 1.0) / (tf + self.k1 * norm)
        top = np.argsort(-scores)[:k]
        return [(self.ids[i], float(scores[i])) for i in top if scores[i] > 0.0]
