"""Chunking keeps tables, API entries and version notes intact; grounding checks catch invented names."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from docrag.chunking import chunk_page
from docrag.config import load_settings
from docrag.grounding import code_identifiers, locate_evidence, unknown_identifiers
from tests.conftest import make_chunk

SETTINGS = load_settings()
MANIFEST = {m["doc"]: m for m in json.loads(Path(SETTINGS.paths.manifest).read_text())}


def chunks_of(doc: str, rows_per_chunk: int = 1):
    m = MANIFEST[doc]
    html = (Path(SETTINGS.paths.corpus_dir) / m["file"]).read_text(encoding="utf-8")
    return chunk_page(html, doc=doc, release=m["release"], url=m["url"], max_chars=SETTINGS.chunking.max_chars,
                      table_rows_per_chunk=rows_per_chunk)


@pytest.mark.parametrize("doc", sorted(MANIFEST))
def test_chunks_are_bounded_unique_and_citable(doc):
    chunks = chunks_of(doc)
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert all(len(c.text) <= SETTINGS.chunking.max_chars for c in chunks)
    assert all(c.url.startswith(MANIFEST[doc]["url"] + "#") and c.anchor for c in chunks)


def test_table_row_is_a_self_contained_record():
    row = next(c for c in chunks_of("datetime") if c.chunk_id.endswith("::row::%V"))
    assert "Directive: %V" in row.text and "Meaning: ISO 8601 week" in row.text and "Example: 01, 02" in row.text


def test_table_footnote_is_resolved_into_its_row():
    row = next(c for c in chunks_of("pathlib") if c.title == "row os.path.relpath()")
    assert "PurePath.relative_to()" in row.text and "lexical operation" in row.text
    assert row.anchor == "corresponding-tools"  # a footnote-reference id is not a citation anchor


def test_api_entry_keeps_signature_and_version_note():
    entry = next(c for c in chunks_of("pathlib") if c.chunk_id == "pathlib::pathlib.Path.copy")
    assert entry.text.startswith("Path.copy(target, *, follow_symlinks=True, preserve_metadata=False)")
    assert "Added in version 3.14." in entry.text and entry.versions == ["3.14"]


def test_whole_table_mode_keeps_rows_under_one_header():
    tables = [c for c in chunks_of("logging", rows_per_chunk=0) if c.kind == "table" and "logrecord-attributes" in c.chunk_id]
    assert tables and all("| Attribute name | Format | Description |" in t.text for t in tables)


def test_code_identifiers_include_format_codes_and_dotted_names():
    names = code_identifiers("Use `%V` with `datetime.strptime()` and preserve_metadata=True.")
    assert {"%V", "datetime.strptime", "preserve_metadata"} <= set(names)


def test_invented_api_name_is_flagged():
    cited = [make_chunk("pathlib.Path.copy", "Path.copy(target)\nCopy this file or directory tree.")]
    assert unknown_identifiers("Use `shutil.copytree()` instead.", "How do I copy?", cited) == ["shutil.copytree"]
    assert unknown_identifiers("Use `pathlib.Path.copy()`.", "How do I copy?", cited) == []


def test_evidence_must_come_from_a_passage():
    p = [make_chunk("os.path.splitext", "Leading periods of the last component of the path are considered to be part of the root")]
    assert locate_evidence("Leading periods of the last component are considered part of the root", "q", p, 0.7) == 0
    assert locate_evidence("Use os.chdir to change directory.", "q", p, 0.7) is None


def test_lexical_support_folds_inflections_but_not_new_facts():
    from docrag.grounding import lexical_support
    cited = [make_chunk("pathlib.Path.info", "Path.info\nReturn a PathInfo object that caches the file type.")]
    assert lexical_support("It returns a PathInfo object, which cached the file type.", "What is Path.info?", cited) == 1.0
    assert lexical_support("It deletes directories recursively.", "What is Path.info?", cited) == 0.0


def test_negation_must_be_backed_by_a_negated_passage_sentence():
    from docrag.grounding import unsupported_negation
    cited = [make_chunk("zoneinfo.ZoneInfoNotFoundError", "exception zoneinfo.ZoneInfoNotFoundError\nRaised when construction "
                        "of a ZoneInfo object fails because the specified key could not be found on the system. "
                        "This is a subclass of KeyError.", doc="zoneinfo")]
    q = "Will except KeyError catch ZoneInfoNotFoundError?"
    assert unsupported_negation("`KeyError` will not catch `ZoneInfoNotFoundError`.", q, cited)
    assert not unsupported_negation("`ZoneInfoNotFoundError` is a subclass of `KeyError`.", q, cited)
    info = [make_chunk("pathlib.Path.info", "Path.info\nMerely accessing Path.info does not perform any filesystem queries.")]
    assert not unsupported_negation("Accessing `Path.info` does not perform any filesystem queries.", "Does Path.info make a system call?", info)
    assert not unsupported_negation("Set exist_ok so it does not fail.", "How do I make mkdir not fail?", info)  # negation asked for
