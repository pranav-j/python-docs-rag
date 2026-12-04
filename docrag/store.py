"""The local vector store: one SQLite file holding documents, chunks with their metadata, and embeddings.

Search is exact (a matrix-vector product over L2-normalised float32 vectors held in memory): with a
few hundred chunks this takes well under a millisecond, so an approximate index would add a dependency
and recall loss for no gain.
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from docrag.chunking import Chunk

INDEX_FILE = "index.sqlite"

SCHEMA = """
CREATE TABLE documents (
    doc TEXT PRIMARY KEY, file TEXT, url TEXT, release TEXT, sha256 TEXT,
    chunk_count INTEGER, ingested_utc TEXT
);
CREATE TABLE chunks (
    position INTEGER PRIMARY KEY, chunk_id TEXT UNIQUE NOT NULL, doc TEXT NOT NULL REFERENCES documents(doc),
    release TEXT, anchor TEXT, url TEXT, kind TEXT, title TEXT,
    section_path TEXT, section_ids TEXT, versions TEXT, text TEXT NOT NULL, embedding BLOB NOT NULL
);
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
"""
_JSON_FIELDS = ("section_path", "section_ids", "versions")


@dataclass(frozen=True)
class DocumentInfo:
    doc: str
    file: str
    url: str
    release: str
    sha256: str
    chunk_count: int
    ingested_utc: str


def write_index(index_dir: Path, documents: list[DocumentInfo], chunks: list[Chunk],
                embeddings: np.ndarray, meta: dict[str, str]) -> Path:
    """Write a fresh index next to the old one, then swap it in atomically."""
    if len(chunks) != len(embeddings):
        raise ValueError(f"{len(chunks)} chunks but {len(embeddings)} embeddings")
    index_dir.mkdir(parents=True, exist_ok=True)
    final, tmp = index_dir / INDEX_FILE, index_dir / (INDEX_FILE + ".tmp")
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    try:
        con.executescript(SCHEMA)
        con.executemany("INSERT INTO documents VALUES (?,?,?,?,?,?,?)", [tuple(asdict(d).values()) for d in documents])
        rows = []
        for pos, (c, vec) in enumerate(zip(chunks, embeddings.astype(np.float32))):
            d = asdict(c)
            rows.append((pos, d["chunk_id"], d["doc"], d["release"], d["anchor"], d["url"], d["kind"], d["title"],
                         *(json.dumps(d[f]) for f in _JSON_FIELDS), d["text"], vec.tobytes()))
        con.executemany("INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        con.executemany("INSERT INTO meta VALUES (?,?)", list(meta.items()))
        con.commit()
    finally:
        con.close()
    tmp.replace(final)
    return final


class Index:
    """Read-only view of a built index, loaded fully into memory."""

    def __init__(self, documents: list[DocumentInfo], chunks: list[Chunk], matrix: np.ndarray, meta: dict[str, str]) -> None:
        self.documents, self.chunks, self.matrix, self.meta = documents, chunks, matrix, meta
        self.by_id = {c.chunk_id: c for c in chunks}
        self.position = {c.chunk_id: i for i, c in enumerate(chunks)}

    @classmethod
    def load(cls, index_dir: Path) -> "Index":
        path = index_dir / INDEX_FILE
        if not path.exists():
            raise FileNotFoundError(f"no index at {path}; run `python ingest.py` first")
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            documents = [DocumentInfo(*row) for row in con.execute("SELECT * FROM documents ORDER BY doc")]
            meta = dict(con.execute("SELECT key, value FROM meta"))
            dim = int(meta["embedding_dim"])
            chunks, vectors = [], []
            cur = con.execute("SELECT chunk_id, doc, release, anchor, url, kind, title, section_path, section_ids, "
                              "versions, text, embedding FROM chunks ORDER BY position")
            for (chunk_id, doc, release, anchor, url, kind, title, path_json, ids_json, versions_json, text, blob) in cur:
                chunks.append(Chunk(chunk_id=chunk_id, doc=doc, release=release, anchor=anchor, url=url, kind=kind,
                                    title=title, section_path=json.loads(path_json), section_ids=json.loads(ids_json),
                                    text=text, versions=json.loads(versions_json)))
                vectors.append(np.frombuffer(blob, dtype=np.float32, count=dim))
        finally:
            con.close()
        return cls(documents, chunks, np.vstack(vectors), meta)

    def dense_search(self, query_vec: np.ndarray, k: int) -> list[tuple[int, float]]:
        scores = self.matrix @ query_vec.astype(np.float32)
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top]
