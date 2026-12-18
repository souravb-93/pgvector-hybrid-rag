"""Postgres backend: pgvector HNSW for dense search, a GIN-indexed tsvector for lexical search.

Postgres has no BM25. `ts_rank_cd` is its closest built-in ranking; it is a different formula,
and the benchmark reports it separately from the in-process BM25 rather than calling it BM25.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import numpy as np

_IDENT = re.compile(r"^[a-z_][a-z0-9_]{0,40}$")
_WORD = re.compile(r"[a-z0-9]+")


def _ident(name: str) -> str:
    if not _IDENT.match(name):
        raise ValueError(f"unsafe table name: {name!r}")
    return name


def literal(vector: np.ndarray) -> str:
    """A pgvector text literal such as '[0.1,0.2]'."""
    return "[" + ",".join(f"{float(x):.7g}" for x in vector) + "]"


def or_query(text: str, limit: int = 64) -> str:
    """A to_tsquery string that matches any word: 'a | b | c'. Only [a-z0-9] survive, so the
    text cannot inject tsquery syntax."""
    words = list(dict.fromkeys(_WORD.findall(text.lower())))[:limit]
    return " | ".join(words)


def schema_sql(table: str, dim: int, *, m: int = 16, ef_construction: int = 64) -> list[str]:
    t = _ident(table)
    if not 1 <= dim <= 2000:  # pgvector indexes at most 2000 dimensions
        raise ValueError("dim must be between 1 and 2000")
    return [
        "CREATE EXTENSION IF NOT EXISTS vector",
        f"CREATE TABLE IF NOT EXISTS {t} ("
        f"id text PRIMARY KEY, body text NOT NULL, embedding vector({int(dim)}) NOT NULL, "
        "tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', body)) STORED)",
        f"CREATE INDEX IF NOT EXISTS {t}_hnsw ON {t} USING hnsw (embedding vector_cosine_ops) "
        f"WITH (m = {int(m)}, ef_construction = {int(ef_construction)})",
        f"CREATE INDEX IF NOT EXISTS {t}_tsv ON {t} USING gin (tsv)",
    ]


class PgStore:
    """Documents with an embedding and a text-search column in one table."""

    def __init__(self, conn: Any, table: str = "documents") -> None:
        self.conn, self.table = conn, _ident(table)

    def create(self, dim: int, **index_options: int) -> None:
        with self.conn.cursor() as cur:
            for statement in schema_sql(self.table, dim, **index_options):
                cur.execute(statement)
        self.conn.commit()

    def drop(self) -> None:
        with self.conn.cursor() as cur:
            cur.execute(f"DROP TABLE IF EXISTS {self.table}")
        self.conn.commit()

    def add(self, ids: Sequence[str], texts: Sequence[str], vectors: np.ndarray) -> None:
        rows = [(i, t, literal(v)) for i, t, v in zip(ids, texts, vectors, strict=True)]
        with self.conn.cursor() as cur:
            cur.executemany(
                f"INSERT INTO {self.table} (id, body, embedding) VALUES (%s, %s, %s::vector) "
                "ON CONFLICT (id) DO UPDATE SET body = EXCLUDED.body, "
                "embedding = EXCLUDED.embedding",
                rows,
            )
        self.conn.commit()

    def count(self) -> int:
        with self.conn.cursor() as cur:
            cur.execute(f"SELECT count(*) FROM {self.table}")
            return int(cur.fetchone()[0])

    def analyze(self) -> None:
        with self.conn.cursor() as cur:
            cur.execute(f"ANALYZE {self.table}")
        self.conn.commit()

    def fetch_texts(self, ids: list[str]) -> list[str]:
        with self.conn.cursor() as cur:
            cur.execute(f"SELECT id, body FROM {self.table} WHERE id = ANY(%s)", (ids,))
            found = dict(cur.fetchall())
        return [found[i] for i in ids]

    def vector_index(self, ef_search: int = 100) -> PgVectorIndex:
        return PgVectorIndex(self, ef_search)

    def lexical_index(self) -> PgLexicalIndex:
        return PgLexicalIndex(self)


class PgVectorIndex:
    """Approximate nearest neighbours through the HNSW index. Higher `ef_search` is more
    accurate and slower; it must be at least the `k` you ask for."""

    def __init__(self, store: PgStore, ef_search: int = 100) -> None:
        if not 1 <= ef_search <= 1000:
            raise ValueError("ef_search must be between 1 and 1000")
        self.store, self.ef_search = store, int(ef_search)

    def search(self, vector: np.ndarray, k: int) -> list[tuple[str, float]]:
        conn = self.store.conn
        with conn.cursor() as cur:
            cur.execute(f"SET hnsw.ef_search = {max(self.ef_search, int(k))}")
            cur.execute(
                f"SELECT id, 1 - (embedding <=> %s::vector) FROM {self.store.table} "
                "ORDER BY embedding <=> %s::vector LIMIT %s",
                (literal(vector), literal(vector), int(k)),
            )
            return [(r[0], float(r[1])) for r in cur.fetchall()]


class PgLexicalIndex:
    def __init__(self, store: PgStore) -> None:
        self.store = store

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        q = or_query(query)
        if not q:
            return []
        with self.store.conn.cursor() as cur:
            cur.execute(
                f"SELECT id, ts_rank_cd(tsv, to_tsquery('english', %s)) AS r "
                f"FROM {self.store.table} WHERE tsv @@ to_tsquery('english', %s) "
                "ORDER BY r DESC LIMIT %s",
                (q, q, int(k)),
            )
            return [(r[0], float(r[1])) for r in cur.fetchall()]
