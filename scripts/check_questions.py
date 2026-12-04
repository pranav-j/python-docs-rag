"""Check questions.jsonl against the saved corpus.

* schema: every row has id, question, category, gold_answer and gold_passages;
* category counts match the brief (9 / 4 / 2 / 1 / 4);
* every gold quote appears in the cited section of the cited document
  (compared after normalising quotes and dropping all whitespace, because Sphinx
  splits inline code into separate elements);
* the terms an unanswerable question hinges on appear nowhere in the corpus.

Run: `python scripts/check_questions.py`. Exits non-zero on any failure.
"""
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from bs4 import BeautifulSoup, Tag

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "corpus"
QUESTIONS = ROOT / "questions.jsonl"

EXPECTED_COUNTS = {
    "single_passage": 9,
    "table_lookup": 4,
    "multi_document": 2,
    "version_dependent": 1,
    "unanswerable": 4,
}
FIELDS = {"id", "question", "category", "gold_answer", "gold_passages"}

# Terms that would have to be documented for an unanswerable question to be answerable.
ABSENT_TERMS = {
    "q17": ["RotatingFileHandler", "maxBytes", "backupCount"],
    "q18": ["dictConfig", "disable_existing_loggers"],
    "q19": ["unsetenv", "putenv", "os.environ"],
    "q20": ["chdir"],
}


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "¶": ""}))
    return re.sub(r"\s+", "", text)


def section_text(soup: BeautifulSoup, anchor: str) -> str | None:
    el = soup.find(id=anchor)
    if not isinstance(el, Tag):
        return None
    if el.name == "dt":  # API entry: the anchor sits on <dt>, the entry is the enclosing <dl>
        el = el.parent
    return el.get_text(" ")


def main() -> int:
    soups = {p.stem: BeautifulSoup(p.read_text(encoding="utf-8"), "lxml") for p in CORPUS.glob("*.html")}
    rows = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines() if line.strip()]
    errors: list[str] = []

    ids = [r.get("id") for r in rows]
    if len(ids) != len(set(ids)):
        errors.append(f"duplicate ids: {[i for i, n in Counter(ids).items() if n > 1]}")
    counts = Counter(r.get("category") for r in rows)
    if dict(counts) != EXPECTED_COUNTS:
        errors.append(f"category counts {dict(counts)} != {EXPECTED_COUNTS}")

    for r in rows:
        if set(r) != FIELDS:
            errors.append(f"{r.get('id')}: fields {sorted(r)} != {sorted(FIELDS)}")
            continue
        answerable = r["category"] != "unanswerable"
        if answerable and not r["gold_passages"]:
            errors.append(f"{r['id']}: answerable question without gold passages")
        if not answerable and r["gold_passages"]:
            errors.append(f"{r['id']}: unanswerable question with gold passages")
        docs = {p["doc"] for p in r["gold_passages"]}
        if r["category"] == "multi_document" and len(docs) < 2:
            errors.append(f"{r['id']}: multi_document question cites only {docs}")
        for p in r["gold_passages"]:
            if p["doc"] not in soups:
                errors.append(f"{r['id']}: unknown doc {p['doc']!r}")
                continue
            text = section_text(soups[p["doc"]], p["section"])
            if text is None:
                errors.append(f"{r['id']}: no anchor #{p['section']} in {p['doc']}")
            elif normalise(p["quote"]) not in normalise(text):
                errors.append(f"{r['id']}: quote not found in {p['doc']}#{p['section']}: {p['quote'][:60]}...")
        for term in ABSENT_TERMS.get(r["id"], []):
            found = [doc for doc, soup in soups.items() if term in soup.get_text(" ")]
            if found:
                errors.append(f"{r['id']}: unanswerable term {term!r} appears in {found}")

    for e in errors:
        print("FAIL", e)
    print(f"{len(rows)} questions, {sum(len(r.get('gold_passages', [])) for r in rows)} gold passages, "
          f"{dict(counts)}: {'OK' if not errors else f'{len(errors)} problem(s)'}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
