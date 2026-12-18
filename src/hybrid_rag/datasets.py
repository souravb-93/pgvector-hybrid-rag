"""BEIR datasets (https://github.com/beir-cellar/beir): a corpus, queries and relevance judgements.

Only three named members are read from the zip; it is never extracted, so a hostile archive
cannot write files.
"""

from __future__ import annotations

import csv
import io
import json
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

_BASE = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets"
_KNOWN = {"scifact", "nfcorpus", "fiqa", "arguana", "scidocs"}


@dataclass
class Dataset:
    name: str
    corpus: dict[str, str]  # id -> "title. text"
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]  # query id -> {doc id: grade}


def download(name: str, cache: Path) -> Path:
    if name not in _KNOWN:
        raise ValueError(f"unknown dataset {name!r}; choose from {sorted(_KNOWN)}")
    target = cache / f"{name}.zip"
    if not target.exists():
        cache.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".part")
        urllib.request.urlretrieve(f"{_BASE}/{name}.zip", tmp)  # noqa: S310 - fixed https URL
        tmp.replace(target)
    return target


def load(path: Path, name: str | None = None, split: str = "test") -> Dataset:
    name = name or path.stem
    corpus: dict[str, str] = {}
    queries: dict[str, str] = {}
    with zipfile.ZipFile(path) as z:
        root = f"{name}/"
        with z.open(f"{root}corpus.jsonl") as fh:
            for line in io.TextIOWrapper(fh, encoding="utf-8"):
                row = json.loads(line)
                corpus[str(row["_id"])] = f"{row.get('title', '')}. {row.get('text', '')}".strip(
                    ". "
                )
        with z.open(f"{root}queries.jsonl") as fh:
            for line in io.TextIOWrapper(fh, encoding="utf-8"):
                row = json.loads(line)
                queries[str(row["_id"])] = row["text"]
        qrels: dict[str, dict[str, int]] = {}
        with z.open(f"{root}qrels/{split}.tsv") as fh:
            reader = csv.reader(io.TextIOWrapper(fh, encoding="utf-8"), delimiter="\t")
            next(reader)  # header
            for qid, did, grade in reader:
                if int(grade) > 0:
                    qrels.setdefault(qid, {})[did] = int(grade)
    return Dataset(name, corpus, {q: queries[q] for q in qrels if q in queries}, qrels)
