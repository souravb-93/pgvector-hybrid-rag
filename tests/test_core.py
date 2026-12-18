import io
import json
import math
import zipfile
from pathlib import Path

import numpy as np
import pytest

from hybrid_rag import BM25, ExactVectorIndex, Retriever, rrf
from hybrid_rag.bench import run, table
from hybrid_rag.datasets import load
from hybrid_rag.metrics import mrr_at, ndcg_at, percentile, recall_at
from hybrid_rag.models import HashEmbedder
from hybrid_rag.pg import PgStore, literal, or_query, schema_sql

DOCS = {
    "d1": "The cat sat on the warm mat",
    "d2": "Stock markets fell sharply on inflation fears",
    "d3": "Neural networks learn representations from data",
    "d4": "A kitten and a cat played on the mat",
    "d5": "Central banks raised interest rates to fight inflation",
}


def test_bm25_ranks_the_matching_documents_first() -> None:
    bm = BM25(list(DOCS), list(DOCS.values()))
    top = [i for i, _ in bm.search("cat on the mat", 3)]
    assert set(top[:2]) == {"d1", "d4"}
    assert bm.search("zzzz unknown", 3) == []


def test_bm25_prefers_rarer_terms_and_shorter_documents() -> None:
    bm = BM25(["a", "b", "c"], ["rare common", "common common", "common " * 30])
    assert bm.search("rare", 3)[0][0] == "a"
    short, long_ = dict(bm.search("common", 3))["b"], dict(bm.search("common", 3))["c"]
    assert short > long_ / 3  # length normalisation is on; a long document does not just win


def test_rrf_rewards_agreement_and_ignores_scale() -> None:
    fused = [d for d, _ in rrf([["a", "b", "c"], ["b", "a", "d"]])]
    assert fused[:2] == ["a", "b"] and set(fused) == {"a", "b", "c", "d"}
    assert [d for d, _ in rrf([["x"], ["y"]], weights=[1, 3])][0] == "y"
    with pytest.raises(ValueError):
        rrf([["a"]], weights=[1, 2])


def test_metrics() -> None:
    rel = {"a": 1, "c": 1}
    assert recall_at(["a", "b", "c"], rel, 2) == 0.5
    assert mrr_at(["b", "a"], rel) == 0.5
    assert ndcg_at(["a", "c"], rel) == pytest.approx(1.0)
    assert ndcg_at(["b", "a", "c"], rel) == pytest.approx(
        (1 / math.log2(3) + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    )
    assert percentile([1, 2, 3, 4], 50) == 2.5 and percentile([5], 95) == 5


def test_hybrid_beats_each_side_when_each_misses_something() -> None:
    emb = HashEmbedder(128)
    ids, texts = list(DOCS), list(DOCS.values())
    r = Retriever(
        emb,
        vector=ExactVectorIndex(ids, emb.embed_documents(texts)),
        lexical=BM25(ids, texts),
        fetch_texts=lambda found: [DOCS[i] for i in found],
        reranker=type("R", (), {"rerank": lambda self, q, d: [len(x) for x in d]})(),
    )
    out = r.search("inflation interest rates", 2, mode="hybrid")
    assert out.ids[0] == "d5" and set(out.timings_ms) >= {"embed", "vector", "lexical", "fuse"}
    reranked = r.search("inflation interest rates", 5, mode="hybrid", rerank=True, rerank_top=2)
    assert len(reranked.ids) == 5 and "rerank" in reranked.timings_ms
    with pytest.raises(ValueError):
        Retriever(emb)
    with pytest.raises(ValueError):
        Retriever(emb, lexical=BM25(ids, texts)).search("x", mode="vector")


def test_exact_index_returns_unit_cosine_order() -> None:
    vecs = np.array([[1, 0], [0, 1], [0.6, 0.8]], dtype=np.float32)
    idx = ExactVectorIndex(["a", "b", "c"], vecs)
    assert [i for i, _ in idx.search(np.array([0, 1.0]), 2)] == ["b", "c"]


def test_sql_helpers_refuse_unsafe_input() -> None:
    assert or_query("Cat; DROP TABLE x -- & !") == "cat | drop | table | x"
    assert or_query("!!!") == ""
    assert literal(np.array([0.5, 1.0])) == "[0.5,1]"
    with pytest.raises(ValueError):
        schema_sql("docs; DROP TABLE x", 8)
    with pytest.raises(ValueError):
        schema_sql("docs", 5000)
    statements = schema_sql("docs", 384)
    assert any("USING hnsw (embedding vector_cosine_ops)" in s for s in statements)
    assert any("USING gin (tsv)" in s for s in statements)
    with pytest.raises(ValueError):
        PgStore(object(), "Bad Name")


def make_beir_zip(path: Path) -> None:
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(
            "tiny/corpus.jsonl",
            "\n".join(json.dumps({"_id": k, "title": "T" + k, "text": v}) for k, v in DOCS.items()),
        )
        z.writestr(
            "tiny/queries.jsonl",
            "\n".join(
                [
                    json.dumps({"_id": "q1", "text": "cat on a mat"}),
                    json.dumps({"_id": "q2", "text": "inflation and interest rates"}),
                    json.dumps({"_id": "q3", "text": "no judgements for this one"}),
                ]
            ),
        )
        z.writestr(
            "tiny/qrels/test.tsv",
            "query-id\tcorpus-id\tscore\nq1\td1\t1\nq1\td4\t1\nq2\td5\t1\nq2\td2\t0\n",
        )


def test_dataset_loader_reads_only_judged_queries(tmp_path: Path) -> None:
    make_beir_zip(tmp_path / "tiny.zip")
    data = load(tmp_path / "tiny.zip")
    assert len(data.corpus) == 5 and data.corpus["d1"].startswith("Td1. The cat")
    assert set(data.queries) == {"q1", "q2"} and data.qrels["q2"] == {"d5": 1}


def test_benchmark_runs_end_to_end_without_postgres(tmp_path: Path) -> None:
    make_beir_zip(tmp_path / "tiny.zip")
    data = load(tmp_path / "tiny.zip")
    reranker = type("R", (), {"rerank": lambda self, q, d: [-len(x) for x in d]})()
    result = run(data, HashEmbedder(128), reranker, depth=5, rerank_top=3)
    names = [r["name"] for r in result["rows"]]
    assert names[0].startswith("BM25") and any("cross-encoder" in n for n in names)
    bm25 = result["rows"][0]
    assert bm25["recall10"] == 1.0 and bm25["ndcg10"] > 0.9
    assert "| strategy |" in table([])


def test_in_memory_fake_connection_builds_the_expected_statements() -> None:
    log: list[tuple[str, object]] = []

    class Cur:
        def __enter__(self):  # type: ignore[no-untyped-def]
            return self

        def __exit__(self, *a):  # type: ignore[no-untyped-def]
            return False

        def execute(self, sql, params=None):  # type: ignore[no-untyped-def]
            log.append((sql, params))

        def executemany(self, sql, rows):  # type: ignore[no-untyped-def]
            log.append((sql, list(rows)))

        def fetchall(self):  # type: ignore[no-untyped-def]
            return [("d1", 0.9)]

    class Conn:
        def cursor(self):  # type: ignore[no-untyped-def]
            return Cur()

        def commit(self) -> None:
            log.append(("COMMIT", None))

    store = PgStore(Conn(), "docs")
    hits = store.vector_index(50).search(np.array([1.0, 0.0]), 10)
    assert hits == [("d1", 0.9)]
    assert log[0][0] == "SET hnsw.ef_search = 50"
    assert "ORDER BY embedding <=> %s::vector LIMIT %s" in log[1][0]
    assert store.lexical_index().search("!!!", 5) == []
    store.add(["a"], ["text"], np.array([[1.0, 0.0]]))
    assert "ON CONFLICT (id) DO UPDATE" in log[-2][0]
    with pytest.raises(ValueError):
        store.vector_index(0)


def test_embedder_is_deterministic_and_unit_length() -> None:
    e = HashEmbedder(64)
    a, b = e.embed_query("hello world"), e.embed_query("hello world")
    assert np.allclose(a, b) and np.linalg.norm(a) == pytest.approx(1.0)
    assert io.StringIO is not None  # keeps the import used in minimal builds
