"""Matching gold passages to chunks, and retrieval metrics.

Chunk boundaries never line up with the quoted gold spans, so a chunk *matches* a gold passage when
1. it comes from the same document and lies inside the cited section (the gold ``section`` is the chunk's
   anchor or one of its enclosing section/entry ids), and
2. it contains at least ``min_recall`` of the quote's distinct word tokens.
Condition 1 stops a generic quote ("Returns False for broken symbolic links.") from matching an unrelated
entry; condition 2 tolerates chunk boundaries and table rows rendered as "Column: value" records.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Iterable

from docrag.chunking import Chunk

_WORD_RE = re.compile(r"%\(\w+\)\w|%:?\w|\w+")


def _tokens(text: str) -> set[str]:
    text = unicodedata.normalize("NFKC", text).translate(
        str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'}))
    return set(_WORD_RE.findall(text.lower()))


def quote_recall(quote: str, text: str) -> float:
    q = _tokens(quote)
    return len(q & _tokens(text)) / len(q) if q else 0.0


def matches_gold(chunk: Chunk, gold: dict[str, str], min_recall: float) -> bool:
    in_section = gold["section"] == chunk.anchor or gold["section"] in chunk.section_ids
    return chunk.doc == gold["doc"] and in_section and quote_recall(gold["quote"], chunk.text) >= min_recall


def gold_hits(chunk_ids: Iterable[str], golds: list[dict[str, str]], by_id: dict[str, Chunk], min_recall: float) -> list[bool]:
    """For each gold passage, whether any of the given chunks matches it."""
    chunks = [by_id[i] for i in chunk_ids if i in by_id]
    return [any(matches_gold(c, g, min_recall) for c in chunks) for g in golds]


def load_questions(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
