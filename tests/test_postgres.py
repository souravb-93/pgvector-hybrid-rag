"""Runs only when PGVECTOR_TEST_DSN points at a Postgres with the pgvector extension available."""

import os

import numpy as np
import pytest

from hybrid_rag.models import HashEmbedder
from hybrid_rag.pg import PgStore
from hybrid_rag.retriever import Retriever

DSN = os.environ.get("PGVECTOR_TEST_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="set PGVECTOR_TEST_DSN to run against Postgres")

DOCS = {
    "d1": "The cat sat on the warm mat",
    "d2": "Stock markets fell sharply on inflation fears",
    "d3": "Neural networks learn representations from data",
    "d4": "A kitten and a cat played on the mat",
}


@pytest.fixture
def store():
    import psycopg

    with psycopg.connect(DSN) as conn:
        s = PgStore(conn, "test_documents")
        s.drop()
        s.create(64)
        emb = HashEmbedder(64)
        s.add(list(DOCS), list(DOCS.values()), emb.embed_documents(list(DOCS.values())))
        yield s
        s.drop()


def test_roundtrip_and_both_searches(store: PgStore) -> None:
    emb = HashEmbedder(64)
    assert store.count() == 4
    top = store.vector_index(40).search(emb.embed_query("cat on a mat"), 2)
    assert {i for i, _ in top} == {"d1", "d4"}
    assert {i for i, _ in store.lexical_index().search("inflation markets", 5)} == {"d2"}
    r = Retriever(emb, vector=store.vector_index(), lexical=store.lexical_index())
    assert r.search("kitten mat", 2, mode="hybrid").ids[0] in {"d1", "d4"}


def test_upsert_replaces_a_document(store: PgStore) -> None:
    emb = HashEmbedder(64)
    store.add(
        ["d3"], ["completely different words about gardening"], emb.embed_documents(["gardening"])
    )
    assert store.count() == 4
    assert store.fetch_texts(["d3"]) == ["completely different words about gardening"]
    assert np.isfinite(store.vector_index().search(emb.embed_query("gardening"), 1)[0][1])
