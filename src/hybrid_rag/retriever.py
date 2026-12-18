"""Hybrid retrieval: dense search and BM25 side by side, rank fusion, optional re-ranking."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

import numpy as np

from hybrid_rag.fusion import rrf
from hybrid_rag.models import Embedder, Reranker

Mode = Literal["vector", "lexical", "hybrid"]


class VectorIndex(Protocol):
    def search(self, vector: np.ndarray, k: int) -> list[tuple[str, float]]: ...


class LexicalIndex(Protocol):
    def search(self, query: str, k: int) -> list[tuple[str, float]]: ...


@dataclass
class Result:
    ids: list[str]
    timings_ms: dict[str, float] = field(default_factory=dict)


class ExactVectorIndex:
    """Brute-force cosine search over unit vectors: the ground truth an approximate index is
    compared with."""

    def __init__(self, ids: Sequence[str], vectors: np.ndarray) -> None:
        self.ids, self.vectors = list(ids), np.asarray(vectors, dtype=np.float32)

    def search(self, vector: np.ndarray, k: int) -> list[tuple[str, float]]:
        sims = self.vectors @ np.asarray(vector, dtype=np.float32)
        top = np.argpartition(-sims, min(k, len(sims) - 1))[:k]
        top = top[np.argsort(-sims[top])]
        return [(self.ids[i], float(sims[i])) for i in top]


class Retriever:
    def __init__(
        self,
        embedder: Embedder,
        *,
        vector: VectorIndex | None = None,
        lexical: LexicalIndex | None = None,
        fetch_texts: Callable[[list[str]], list[str]] | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        if vector is None and lexical is None:
            raise ValueError("give a vector index, a lexical index, or both")
        if reranker is not None and fetch_texts is None:
            raise ValueError("re-ranking needs fetch_texts to read the candidate documents")
        self.embedder, self.vector, self.lexical = embedder, vector, lexical
        self.fetch_texts, self.reranker = fetch_texts, reranker

    def search(
        self,
        query: str,
        k: int = 10,
        *,
        mode: Mode = "hybrid",
        depth: int = 100,
        rerank_top: int = 30,
        rerank: bool = False,
        weights: Sequence[float] | None = None,
    ) -> Result:
        """`depth` is how many candidates each retriever contributes before fusion."""
        timings: dict[str, float] = {}

        def timed(name: str, fn: Callable[[], object]) -> object:
            start = time.perf_counter()
            out = fn()
            timings[name] = (time.perf_counter() - start) * 1000.0
            return out

        lists: list[list[str]] = []
        if mode in ("vector", "hybrid"):
            if self.vector is None:
                raise ValueError("no vector index")
            vec = timed("embed", lambda: self.embedder.embed_query(query))
            hits = timed("vector", lambda: self.vector.search(vec, depth))  # type: ignore[union-attr,arg-type]
            lists.append([i for i, _ in hits])  # type: ignore[union-attr]
        if mode in ("lexical", "hybrid"):
            if self.lexical is None:
                raise ValueError("no lexical index")
            hits = timed("lexical", lambda: self.lexical.search(query, depth))  # type: ignore[union-attr]
            lists.append([i for i, _ in hits])  # type: ignore[union-attr]

        if len(lists) == 1:
            ranked = lists[0]
        else:
            ranked = [i for i, _ in timed("fuse", lambda: rrf(lists, weights=weights))]  # type: ignore[union-attr]

        if rerank:
            if self.reranker is None or self.fetch_texts is None:
                raise ValueError("no reranker configured")
            head = ranked[:rerank_top]
            texts = self.fetch_texts(head)
            scores = timed("rerank", lambda: self.reranker.rerank(query, texts))  # type: ignore[union-attr]
            order = sorted(range(len(head)), key=lambda i: -scores[i])  # type: ignore[index]
            ranked = [head[i] for i in order] + ranked[rerank_top:]
        return Result(ranked[:k], timings)
