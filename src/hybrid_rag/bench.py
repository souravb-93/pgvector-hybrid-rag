"""Benchmark every retrieval strategy on one BEIR dataset.

    python -m hybrid_rag.bench --dataset scifact --out results
    python -m hybrid_rag.bench --dataset scifact --dsn postgresql://... --out results

Without --dsn only the in-process strategies run (exact vector search, BM25). With a DSN the
same corpus is loaded into Postgres and the pgvector HNSW and full-text strategies run too.
Latency is the sum of the retrieval stages for one query (query embedding included), measured on
whatever machine ran this: compare rows within one run, not numbers across machines.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from hybrid_rag import metrics
from hybrid_rag.datasets import Dataset, download, load
from hybrid_rag.models import Embedder, Reranker
from hybrid_rag.retriever import ExactVectorIndex, Mode, Retriever
from hybrid_rag.text import BM25


@dataclass
class Row:
    name: str
    ndcg10: float
    recall10: float
    recall100: float
    mrr10: float
    p50_ms: float
    p95_ms: float
    ann_overlap10: float | None = None  # share of the exact top 10 that the index also returned


def evaluate(
    name: str,
    retriever: Retriever,
    data: Dataset,
    *,
    mode: Mode,
    rerank: bool = False,
    depth: int = 100,
    exact_top10: dict[str, list[str]] | None = None,
    warmup: int = 5,
) -> Row:
    qids = list(data.queries)
    for qid in qids[:warmup]:  # first calls pay for caches and lazy loading
        retriever.search(data.queries[qid], 100, mode=mode, rerank=rerank, depth=depth)
    nd, r10, r100, mrr, lat, overlap = [], [], [], [], [], []
    for qid in qids:
        res = retriever.search(data.queries[qid], 100, mode=mode, rerank=rerank, depth=depth)
        rel = data.qrels[qid]
        nd.append(metrics.ndcg_at(res.ids, rel, 10))
        r10.append(metrics.recall_at(res.ids, rel, 10))
        r100.append(metrics.recall_at(res.ids, rel, 100))
        mrr.append(metrics.mrr_at(res.ids, rel, 10))
        lat.append(sum(res.timings_ms.values()))
        if exact_top10 is not None:
            want = set(exact_top10[qid])
            overlap.append(len(want & set(res.ids[:10])) / max(len(want), 1))

    def mean(xs: list[float]) -> float:
        return sum(xs) / len(xs)

    return Row(
        name,
        mean(nd),
        mean(r10),
        mean(r100),
        mean(mrr),
        metrics.percentile(lat, 50),
        metrics.percentile(lat, 95),
        mean(overlap) if overlap else None,
    )


def table(rows: list[Row]) -> str:
    out = [
        "| strategy | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | p50 ms | p95 ms "
        "| HNSW vs exact |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        ann = "-" if r.ann_overlap10 is None else f"{r.ann_overlap10:.3f}"
        out.append(
            f"| {r.name} | {r.ndcg10:.3f} | {r.recall10:.3f} | {r.recall100:.3f} | {r.mrr10:.3f} "
            f"| {r.p50_ms:.1f} | {r.p95_ms:.1f} | {ann} |"
        )
    return "\n".join(out)


def run(
    data: Dataset,
    embedder: Embedder,
    reranker: Reranker | None,
    *,
    dsn: str | None = None,
    depth: int = 100,
    ef_search: int = 100,
    rerank_top: int = 30,
) -> dict[str, Any]:
    ids = list(data.corpus)
    texts = [data.corpus[i] for i in ids]
    t0 = time.perf_counter()
    vectors = embedder.embed_documents(texts)
    embed_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    bm25 = BM25(ids, texts)
    bm25_build_seconds = time.perf_counter() - t0
    exact = ExactVectorIndex(ids, vectors)
    by_id = data.corpus

    def fetch(found: list[str]) -> list[str]:
        return [by_id[i] for i in found]

    def make(**kw: Any) -> Retriever:
        return Retriever(embedder, fetch_texts=fetch, reranker=reranker, **kw)

    mem = make(vector=exact, lexical=bm25)
    exact_top10 = {
        q: mem.search(data.queries[q], 10, mode="vector", depth=depth).ids for q in data.queries
    }
    rows = [
        evaluate("BM25 (in-process)", mem, data, mode="lexical", depth=depth),
        evaluate("dense, exact search", mem, data, mode="vector", depth=depth),
        evaluate("hybrid: BM25 + dense, RRF", mem, data, mode="hybrid", depth=depth),
    ]
    if reranker is not None:
        rows.append(
            evaluate(
                f"hybrid + cross-encoder (top {rerank_top})",
                _with_rerank_top(mem, rerank_top),
                data,
                mode="hybrid",
                rerank=True,
                depth=depth,
            )
        )
    pg_info: dict[str, Any] = {}
    if dsn:
        pg_info = _pg_rows(
            rows, dsn, data, embedder, vectors, ids, texts, make, exact_top10,
            depth=depth, ef_search=ef_search, rerank=reranker is not None, rerank_top=rerank_top,
        )  # fmt: skip
    return {
        "dataset": data.name,
        "documents": len(ids),
        "queries": len(data.queries),
        "embedding_dim": embedder.dim,
        "embed_corpus_seconds": round(embed_seconds, 1),
        "bm25_build_seconds": round(bm25_build_seconds, 2),
        "machine": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}",
        "settings": {"depth": depth, "ef_search": ef_search, "rerank_top": rerank_top},
        "postgres": pg_info,
        "rows": [asdict(r) for r in rows],
        "table": table(rows),
    }


class _with_rerank_top:  # noqa: N801 - a thin adapter, named like a function for readability
    """Fixes `rerank_top` so `evaluate` can stay generic."""

    def __init__(self, inner: Retriever, top: int) -> None:
        self.inner, self.top = inner, top

    def search(self, query: str, k: int, **kw: Any):  # type: ignore[no-untyped-def]
        return self.inner.search(query, k, rerank_top=self.top, **kw)


def _pg_rows(
    rows: list[Row],
    dsn: str,
    data: Dataset,
    embedder: Embedder,
    vectors: Any,
    ids: list[str],
    texts: list[str],
    make: Any,
    exact_top10: dict[str, list[str]],
    *,
    depth: int,
    ef_search: int,
    rerank: bool,
    rerank_top: int,
) -> dict[str, Any]:
    import psycopg

    from hybrid_rag.pg import PgStore

    with psycopg.connect(dsn) as conn:
        store = PgStore(conn, "bench_documents")
        store.drop()
        store.create(embedder.dim)
        t0 = time.perf_counter()
        for start in range(0, len(ids), 1000):
            sl = slice(start, start + 1000)
            store.add(ids[sl], texts[sl], vectors[sl])
        load_seconds = time.perf_counter() - t0
        store.analyze()
        with conn.cursor() as cur:
            cur.execute("SELECT version()")
            version = cur.fetchone()[0]
            cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            pgv = cur.fetchone()[0]
            cur.execute("SELECT pg_size_pretty(pg_total_relation_size('bench_documents'))")
            size = cur.fetchone()[0]
        hnsw = store.vector_index(ef_search)
        pg = make(vector=hnsw, lexical=store.bm25_index())
        pg_fts = make(vector=hnsw, lexical=store.lexical_index())
        rows.append(evaluate("Postgres BM25 (SQL)", pg, data, mode="lexical", depth=depth))
        rows.append(
            evaluate("Postgres full-text ts_rank_cd (not BM25)", pg_fts, data, mode="lexical")
        )
        rows.append(
            evaluate(
                f"pgvector HNSW (ef_search={ef_search})",
                pg,
                data,
                mode="vector",
                depth=depth,
                exact_top10=exact_top10,
            )
        )
        rows.append(
            evaluate("hybrid in Postgres: BM25 + HNSW, RRF", pg, data, mode="hybrid", depth=depth)
        )
        rows.append(
            evaluate(
                "hybrid in Postgres: ts_rank_cd + HNSW, RRF",
                pg_fts,
                data,
                mode="hybrid",
                depth=depth,
            )
        )
        if rerank:
            rows.append(
                evaluate(
                    f"hybrid in Postgres: BM25 + HNSW + cross-encoder (top {rerank_top})",
                    _with_rerank_top(pg, rerank_top),
                    data,
                    mode="hybrid",
                    rerank=True,
                    depth=depth,
                )
            )
        store.drop()
    return {
        "server": version.split(",")[0],
        "pgvector": pgv,
        "load_seconds": round(load_seconds, 1),
        "table_and_index_size": size,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="hybrid_rag.bench")
    p.add_argument("--dataset", default="scifact")
    p.add_argument("--cache", default=".cache")
    p.add_argument("--dsn", help="Postgres connection string with the pgvector extension")
    p.add_argument("--out", default="results", help="writes <out>.json and <out>.md")
    p.add_argument("--depth", type=int, default=100)
    p.add_argument("--ef-search", type=int, default=100)
    p.add_argument("--rerank-top", type=int, default=30)
    p.add_argument("--no-rerank", action="store_true")
    p.add_argument("--max-queries", type=int)
    p.add_argument("--embedder", default="BAAI/bge-small-en-v1.5")
    p.add_argument("--reranker", default="Xenova/ms-marco-MiniLM-L-6-v2")
    a = p.parse_args(argv)

    from hybrid_rag.models import FastEmbedder, FastReranker

    data = load(download(a.dataset, Path(a.cache)), a.dataset)
    if a.max_queries:
        keep = list(data.queries)[: a.max_queries]
        data.queries = {q: data.queries[q] for q in keep}
    embedder = FastEmbedder(a.embedder)
    reranker = None if a.no_rerank else FastReranker(a.reranker)
    result = run(
        data, embedder, reranker, dsn=a.dsn, depth=a.depth, ef_search=a.ef_search,
        rerank_top=a.rerank_top,
    )  # fmt: skip
    result["models"] = {"embedder": a.embedder, "reranker": None if a.no_rerank else a.reranker}
    out = Path(a.out)
    out.with_suffix(".json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    out.with_suffix(".md").write_text(result["table"] + "\n", encoding="utf-8")
    print(result["table"])
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
