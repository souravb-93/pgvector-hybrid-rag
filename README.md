# pgvector-hybrid-rag

Hybrid retrieval on Postgres: **BM25 plus dense vectors on pgvector HNSW**, rank fusion, optional
cross-encoder re-ranking, and a **benchmark you can rerun** on a public dataset. The numbers below
were measured by this repo's CI against a real PostgreSQL 16 with pgvector 1.0; two of them
disagree with what you might expect, and that is reported as measured.

## Results: BEIR SciFact (5,183 documents, 300 test queries)
Embeddings: `BAAI/bge-small-en-v1.5` (384 dimensions). Re-ranker: `Xenova/ms-marco-MiniLM-L-6-v2`.
Each retriever contributes its top 100 to fusion; the re-ranker sees the top 30.

| strategy | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | p50 ms | p95 ms | HNSW vs exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 (in-process) | 0.667 | 0.787 | 0.886 | 0.635 | 2.3 | 5.6 | - |
| dense, exact search | 0.725 | 0.841 | 0.955 | 0.693 | 17.9 | 32.9 | - |
| hybrid: BM25 + dense, RRF | 0.720 | 0.838 | **0.965** | 0.688 | 24.6 | 52.7 | - |
| hybrid + cross-encoder (top 30) | 0.696 | 0.838 | 0.965 | 0.659 | 2117.5 | 2671.3 | - |
| **Postgres BM25 (SQL)** | 0.667 | 0.787 | 0.886 | 0.635 | 57.4 | 64.1 | - |
| Postgres full-text `ts_rank_cd` (not BM25) | 0.323 | 0.496 | 0.750 | 0.272 | 39.2 | 84.4 | - |
| **pgvector HNSW** (`ef_search=100`) | 0.725 | 0.841 | 0.952 | 0.693 | 12.8 | 19.4 | 0.998 |
| **hybrid in Postgres: BM25 + HNSW, RRF** | 0.719 | 0.838 | **0.965** | 0.687 | 26.8 | 48.0 | - |
| hybrid in Postgres: `ts_rank_cd` + HNSW, RRF | 0.595 | 0.715 | 0.945 | 0.566 | 51.8 | 105.9 | - |
| hybrid in Postgres: BM25 + HNSW + cross-encoder | 0.696 | 0.838 | 0.965 | 0.659 | 2086.6 | 2652.9 | - |

"HNSW vs exact" is the share of the exact top 10 that the index also returned. Latency is the sum
of the retrieval stages for one query, **including embedding the query**, on a shared 2-vCPU GitHub
runner (Linux, Python 3.12.16, one run); compare rows with each other, not with other machines.
The corpus took about 10 minutes to embed on that runner and 18.6 s to load into Postgres (39 MB
with its indexes). Raw output: the `benchmark-results` artifact of the latest `ci` run.

### What the numbers say
- **Postgres has no BM25, and its built-in ranking is not a substitute.** `ts_rank_cd` scored
  0.323 nDCG@10 against BM25's 0.667, and fusing it with the vectors made the hybrid *worse*
  (0.595) than vectors alone. BM25 is computed here in plain SQL from a postings table
  (`PgBM25Index`); it returns the **same ranking and scores as the in-process BM25** (checked by a
  test against real Postgres, and visible as identical metrics in the table).
- **Hybrid did not beat dense on this dataset's top-10 quality.** nDCG@10 is 0.720 against 0.725.
  What fusion bought is depth: Recall@100 rises from 0.955 to 0.965, which matters when a
  re-ranker or an LLM reads the candidate list. SciFact is scientific claim verification, where a
  good dense model already does well; datasets with rare identifiers or exact terms favour
  lexical matching more, and this repo's `--dataset` flag can test them (nfcorpus, fiqa, arguana,
  scidocs).
- **The cross-encoder made quality worse and was about 100 times slower.** An MS MARCO re-ranker
  is trained on web questions, not scientific claims, and on this dataset it demoted good
  candidates (0.720 to 0.696) while taking about 2 seconds a query on CPU. A re-ranker should be
  chosen and measured per domain, not assumed to help.
- **HNSW matched exact search.** At `ef_search=100` it returned 99.8% of the exact top 10 with
  the same nDCG. At 5,000 documents an index cannot show its real benefit, so the latency gap
  here (12.8 ms against 17.9 ms, mostly query embedding in both) says nothing about scale.
- RRF used its common defaults (`k=60`, equal weights). I did not tune them on the test queries:
  that would leak the answers into the setting.

## Use
```python
from hybrid_rag import BM25, ExactVectorIndex, Retriever
from hybrid_rag.models import FastEmbedder

emb = FastEmbedder()                       # local ONNX model, no API key
retriever = Retriever(emb, vector=ExactVectorIndex(ids, emb.embed_documents(texts)),
                      lexical=BM25(ids, texts))
retriever.search("does vitamin D reduce fracture risk?", k=10, mode="hybrid").ids
```
In Postgres:
```python
import psycopg
from hybrid_rag.pg import PgStore
with psycopg.connect(dsn) as conn:
    store = PgStore(conn, "documents"); store.create(emb.dim)       # HNSW + GIN + BM25 postings
    store.add(ids, texts, emb.embed_documents(texts)); store.analyze()
    r = Retriever(emb, vector=store.vector_index(ef_search=100), lexical=store.bm25_index())
```
Rerun the benchmark (add `--dsn` for the Postgres rows):
```
pip install -e ".[dev]"
python -m hybrid_rag.bench --dataset scifact --dsn postgresql://postgres:postgres@localhost:5432/postgres
```
`docker run -p 5432:5432 -e POSTGRES_PASSWORD=postgres pgvector/pgvector:pg16` gives a database
with the extension.

## Design
- `text.BM25`: Okapi BM25 (`k1=1.2`, `b=0.75`) over an in-memory inverted index.
- `fusion.rrf`: reciprocal rank fusion, which needs only ranks, so BM25 scores and cosine
  distances never have to be put on one scale. Deterministic tie-breaking.
- `pg.PgStore`: one table with a `vector(n)` column and HNSW index (`vector_cosine_ops`), a
  generated `tsvector` column with a GIN index, and two small tables for BM25. All identifiers
  are validated, values are parameters, and the tsquery text is rebuilt from `[a-z0-9]` words so
  user text cannot inject query syntax.
- `retriever.Retriever`: dense, lexical or hybrid, optional re-ranking, and a per-stage timing
  breakdown (`embed`, `vector`, `lexical`, `fuse`, `rerank`).
- `bench`: runs every strategy, computes nDCG, recall, MRR and latency percentiles, and writes
  JSON plus a Markdown table. Datasets are read straight from the BEIR zip without extracting it.

## Status: what is and is not verified
- Verified in CI: 15 tests pass against a real `pgvector/pgvector:pg16` service (schema, HNSW
  search, SQL BM25 equal to in-process BM25, upsert, SQL helpers), and the benchmark above ran
  there. The non-Postgres rows were also reproduced on a Windows laptop with identical quality
  metrics.
- **One run, one dataset.** There are no confidence intervals and no repeats, and 300 queries
  cannot separate differences of a point or two (hybrid against dense is within that noise).
  Latency comes from a noisy shared runner.
- **Scale is untested.** 5,183 documents say nothing about millions: SQL BM25 recomputes
  collection statistics on every query (57 ms here, a materialised view or cache would be needed),
  and HNSW build time, memory and `ef_search` trade-offs only show up on larger corpora.
- Embedding and re-ranking models are small CPU models chosen so anyone can rerun this; a larger
  model or a GPU would change both quality and latency.
- Not built: filtering by metadata, incremental updates of collection statistics, query-time
  weights tuned per dataset, and a managed (RDS) run. For the AWS side see
  `terraform-aws-genai-platform`.

MIT licensed.
