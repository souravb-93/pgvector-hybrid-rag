"""Postgres backend: pgvector HNSW for dense search, plus two lexical options in the same database.

BM25 is computed in SQL from a postings table (`PgBM25Index`), and the built-in full-text ranking
(`ts_rank_cd`, `PgLexicalIndex`) is kept for comparison. They are different formulas and the
benchmark reports them separately; the second is not BM25.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np

from hybrid_rag.text import tokens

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


def bm25_schema_sql(table: str) -> list[str]:
    """Postings and length tables that let plain SQL compute BM25 (Postgres has none built in)."""
    t = _ident(table)
    return [
        f"CREATE TABLE IF NOT EXISTS {t}_postings ("
        "term text NOT NULL, doc_id text NOT NULL, tf integer NOT NULL, "
        "PRIMARY KEY (term, doc_id))",
        f"CREATE TABLE IF NOT EXISTS {t}_docstats (id text PRIMARY KEY, len integer NOT NULL)",
    ]


class PgStore:
    """Documents with an embedding, a text-search column and BM25 postings."""

    def __init__(self, conn: Any, table: str = "documents") -> None:
        self.conn, self.table = conn, _ident(table)

    def create(self, dim: int, **index_options: int) -> None:
        with self.conn.cursor() as cur:
            for statement in [
                *schema_sql(self.table, dim, **index_options),
                *bm25_schema_sql(self.table),
            ]:
                cur.execute(statement)
        self.conn.commit()

    def drop(self) -> None:
        with self.conn.cursor() as cur:
            for suffix in ("", "_postings", "_docstats"):
                cur.execute(f"DROP TABLE IF EXISTS {self.table}{suffix}")
        self.conn.commit()

    def add(self, ids: Sequence[str], texts: Sequence[str], vectors: np.ndarray) -> None:
        rows = [(i, t, literal(v)) for i, t, v in zip(ids, texts, vectors, strict=True)]
        postings: list[tuple[str, str, int]] = []
        lengths: list[tuple[str, int]] = []
        for doc_id, text in zip(ids, texts, strict=True):
            counts = Counter(tokens(text))
            lengths.append((doc_id, sum(counts.values())))
            postings += [(term, doc_id, tf) for term, tf in counts.items()]
        with self.conn.cursor() as cur:
            cur.executemany(
                f"INSERT INTO {self.table} (id, body, embedding) VALUES (%s, %s, %s::vector) "
                "ON CONFLICT (id) DO UPDATE SET body = EXCLUDED.body, "
                "embedding = EXCLUDED.embedding",
                rows,
            )
            cur.execute(f"DELETE FROM {self.table}_postings WHERE doc_id = ANY(%s)", (list(ids),))
            cur.executemany(
                f"INSERT INTO {self.table}_postings (term, doc_id, tf) VALUES (%s, %s, %s)",
                postings,
            )
            cur.executemany(
                f"INSERT INTO {self.table}_docstats (id, len) VALUES (%s, %s) "
                "ON CONFLICT (id) DO UPDATE SET len = EXCLUDED.len",
                lengths,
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
        """Postgres full-text ranking (ts_rank_cd). Not BM25; see `bm25_index`."""
        return PgLexicalIndex(self)

    def bm25_index(self, k1: float = 1.2, b: float = 0.75) -> PgBM25Index:
        return PgBM25Index(self, k1, b)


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


class PgBM25Index:
    """Okapi BM25 computed in SQL from the postings table: the same formula, tokenizer and
    parameters as `hybrid_rag.text.BM25`, so the two return the same ranking.

    Collection statistics are recomputed on every query, which is cheap for thousands of
    documents and would need a cache or a materialised view for millions.
    """

    _SQL = """
        WITH q AS (SELECT DISTINCT unnest(%(terms)s::text[]) AS term),
        stats AS (SELECT count(*)::float8 AS n, avg(len)::float8 AS avgdl FROM {t}_docstats),
        df AS (
            SELECT p.term, count(*)::float8 AS df FROM {t}_postings p JOIN q USING (term)
            GROUP BY p.term
        )
        SELECT p.doc_id,
               sum(ln(1 + (stats.n - df.df + 0.5) / (df.df + 0.5))
                   * p.tf * (%(k1)s + 1)
                   / (p.tf + %(k1)s * (1 - %(b)s + %(b)s * d.len / stats.avgdl))) AS score
        FROM {t}_postings p
        JOIN q USING (term) JOIN df USING (term)
        JOIN {t}_docstats d ON d.id = p.doc_id
        CROSS JOIN stats
        GROUP BY p.doc_id
        ORDER BY score DESC, p.doc_id
        LIMIT %(k)s
    """

    def __init__(self, store: PgStore, k1: float = 1.2, b: float = 0.75) -> None:
        self.store, self.k1, self.b = store, float(k1), float(b)

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        terms = sorted(set(tokens(query)))
        if not terms:
            return []
        with self.store.conn.cursor() as cur:
            cur.execute(
                self._SQL.format(t=self.store.table),
                {"terms": terms, "k1": self.k1, "b": self.b, "k": int(k)},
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
