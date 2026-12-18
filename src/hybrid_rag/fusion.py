"""Combining ranked lists."""

from __future__ import annotations

from collections.abc import Sequence


def rrf(
    rankings: Sequence[Sequence[str]], *, k: int = 60, weights: Sequence[float] | None = None
) -> list[tuple[str, float]]:
    """Reciprocal rank fusion: each list gives a document weight / (k + rank).

    It needs only ranks, so it does not matter that BM25 scores and cosine distances are on
    different scales. Ties are broken by the first list's order, then by id, so it is stable.
    """
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("one weight per ranking")
    score: dict[str, float] = {}
    first_seen: dict[str, int] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        for rank, doc in enumerate(ranking, start=1):
            score[doc] = score.get(doc, 0.0) + weight / (k + rank)
            first_seen.setdefault(doc, len(first_seen))
    return sorted(score.items(), key=lambda kv: (-kv[1], first_seen[kv[0]], kv[0]))
