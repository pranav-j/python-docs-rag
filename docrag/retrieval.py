"""Hybrid retrieval: dense similarity and BM25, fused with reciprocal rank fusion (RRF).

Dense search finds paraphrases ("files and directories stay when copying" -> Path.copy); BM25 finds exact
identifiers that embeddings blur, such as ``%V``, ``funcName`` or ``relpath`` among dozens of near-identical
entries. RRF combines the two rankings without having to calibrate their scores against each other.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable

from docrag.chunking import Chunk
from docrag.config import RetrievalConfig
from docrag.models import Embedder
from docrag.store import Index

_TOKEN_RE = re.compile(r"%\(\w+\)\w|%:?[A-Za-z]|[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)*")
_CAMEL_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+")
_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i if in into is it its me my of on or so that the then "
    "there these this to was what when where which while who why will with without you your".split()
)


def tokenize(text: str) -> list[str]:
    """Lower-cased words, plus the parts of snake_case/camelCase names; format codes keep their case."""
    out: list[str] = []
    for tok in _TOKEN_RE.findall(text):
        if tok.startswith("%"):
            out.append(tok)  # %Y and %y are different directives
            continue
        low = tok.lower()
        if low in _STOPWORDS:
            continue
        out.append(low)
        parts = [p.lower() for p in _CAMEL_RE.findall(tok)] if not tok.islower() else low.split("_")
        out.extend(p for p in parts if p and p != low and p not in _STOPWORDS)
    return out


class BM25:
    """Okapi BM25 over the chunks' search text."""

    def __init__(self, texts: Iterable[str], k1: float, b: float) -> None:
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(tf.values()) for tf in self.tfs]
        self.avg_len = sum(self.lengths) / max(len(self.lengths), 1)
        df = Counter(term for tf in self.tfs for term in tf)
        n = len(self.tfs)
        self.idf = {term: math.log(1 + (n - d + 0.5) / (d + 0.5)) for term, d in df.items()}

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        terms = [t for t in set(tokenize(query)) if t in self.idf]
        scores = []
        for i, tf in enumerate(self.tfs):
            norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_len)
            s = sum(self.idf[t] * tf[t] * (self.k1 + 1) / (tf[t] + norm) for t in terms if t in tf)
            if s > 0:
                scores.append((i, s))
        scores.sort(key=lambda x: -x[1])
        return scores[:k]


@dataclass(frozen=True)
class Candidate:
    chunk: Chunk
    score: float                 # fused RRF score (or the single method's score in dense/bm25 mode)
    dense_rank: int | None       # 1-based rank in the dense list, None if absent
    bm25_rank: int | None


class Retriever:
    def __init__(self, index: Index, embedder: Embedder, cfg: RetrievalConfig) -> None:
        self.index, self.embedder, self.cfg = index, embedder, cfg
        self.bm25 = BM25((c.search_text for c in index.chunks), k1=cfg.bm25_k1, b=cfg.bm25_b)

    def search(self, query: str, k: int, exclude: frozenset[str] = frozenset()) -> list[Candidate]:
        """Top-k chunks for ``query``, skipping ids in ``exclude`` (chunks already seen on an earlier attempt)."""
        extra = len(exclude)
        dense = self.index.dense_search(self.embedder.embed_query(query), self.cfg.dense_candidates + extra) \
            if self.cfg.mode in ("hybrid", "dense") else []
        lexical = self.bm25.search(query, self.cfg.bm25_candidates + extra) if self.cfg.mode in ("hybrid", "bm25") else []
        dense_rank = {i: r for r, (i, _) in enumerate(dense, 1)}
        bm25_rank = {i: r for r, (i, _) in enumerate(lexical, 1)}
        if self.cfg.mode == "hybrid":
            fused: dict[int, float] = {}
            for ranks in (dense_rank, bm25_rank):
                for i, r in ranks.items():
                    fused[i] = fused.get(i, 0.0) + 1.0 / (self.cfg.rrf_k + r)
            ranked = sorted(fused.items(), key=lambda x: -x[1])
        else:
            ranked = dense or lexical
        out = []
        for i, score in ranked:
            chunk = self.index.chunks[i]
            if chunk.chunk_id in exclude:
                continue
            out.append(Candidate(chunk, score, dense_rank.get(i), bm25_rank.get(i)))
            if len(out) == k:
                break
        return out
