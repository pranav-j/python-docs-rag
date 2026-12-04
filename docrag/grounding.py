"""Deterministic grounding checks that run before the LLM verifier.

The commonest failure of a small model answering Python questions is naming an API from memory
(``shutil.copytree``, ``os.chdir``) that the passages never mention. That is cheap to catch exactly:
every code identifier in the answer must appear in the cited passages or in the question itself.
"""
from __future__ import annotations

import re
from typing import Sequence

from docrag.chunking import Chunk

CITATION_RE = re.compile(r"\[(\d+)\]")
_BACKTICK_RE = re.compile(r"`([^`]+)`")
# Bare identifiers that look like code: dotted names, snake_case, calls, format codes.
_CODEISH_RE = re.compile(r"%\(\w+\)\w|%:?[A-Za-z]\b|\b[A-Za-z_][\w]*(?:\.[A-Za-z_]\w*)+\(?|\b[a-z]+_[a-z_]+\b|\b\w+\(\)")
_LITERALS = {"true", "false", "none"}


def cited_numbers(answer: str) -> list[int]:
    seen: list[int] = []
    for m in CITATION_RE.finditer(answer):
        n = int(m.group(1))
        if n not in seen:
            seen.append(n)
    return seen


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", text).replace("’", "'").replace("“", '"').replace("”", '"')


def _names(span: str) -> list[str]:
    """Identifier-like names inside a code span: `Path.exists(follow_symlinks=False)` -> Path.exists, follow_symlinks."""
    names = re.findall(r"%\(\w+\)\w|%:?[A-Za-z]|[A-Za-z_][\w]*(?:\.[A-Za-z_]\w*)*", span)
    return [n for n in names if n.lower() not in _LITERALS and (len(n) > 2 or n.startswith("%"))]


def code_identifiers(answer: str) -> list[str]:
    text = CITATION_RE.sub("", answer)
    found: list[str] = []
    for span in _BACKTICK_RE.findall(text):
        found.extend(_names(span))
    for m in _CODEISH_RE.finditer(_BACKTICK_RE.sub(" ", text)):
        found.extend(_names(m.group(0)))
    return list(dict.fromkeys(found))


def _present(name: str, haystack: str) -> bool:
    """A dotted name passes if it, or a shorter suffix of it (pathlib.Path.copy -> Path.copy), is present."""
    if name.startswith("%"):  # format codes such as %V are short but exact
        return name in haystack
    parts = name.split(".")
    return any(_squash(".".join(parts[i:])) in haystack for i in range(len(parts)) if len(".".join(parts[i:])) > 2)


def split_sentences(answer: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z`(\[])", CITATION_RE.sub("", answer).strip())
    return [p.strip() for p in parts if p.strip()]


def check_citations(answer: str, numbers: Sequence[int], n_passages: int) -> list[str]:
    """Answer-level checks: there is an answer, it cites something, and every citation exists."""
    if not answer.strip():
        return ["the answer is empty"]
    issues = []
    if not numbers:
        issues.append("the answer cites no passage")
    bad = [n for n in numbers if not 1 <= n <= n_passages]
    if bad:
        issues.append(f"the answer cites passages that do not exist: {bad}")
    return issues


def unknown_identifiers(sentence: str, question: str, cited: Sequence[Chunk]) -> list[str]:
    """Code names in the sentence that appear neither in the cited passages nor in the question."""
    haystack = _squash("\n".join(c.search_text for c in cited) + "\n" + question)
    return [name for name in code_identifiers(sentence) if not _present(name, haystack)]


_STOP = frozenset(
    "a an and are as at be been by can do does for from has have how i if in into is it its may me my of on or so "
    "that the then there these this those to was were what when where which while who why will with you your "
    "not no yes also only use used using "
    # words that frame an answer rather than state a documented fact
    "should must need needs set like pass include way example function method".split()
)


def lexical_support(sentence: str, question: str, cited: Sequence[Chunk]) -> float:
    """Share of the sentence's content words, beyond those taken from the question, found in the cited passages.

    Words are compared after folding inflections, so a faithful paraphrase ("caches" for "cache") is not penalised.

    Returns 0.0 when every content word comes from the question (nothing to support lexically).
    """
    words = {_stem(w) for w in _words(sentence) if w not in _STOP and len(w) > 1} - {_stem(w) for w in _words(question)}
    if not words:
        return 0.0
    passage_words = {_stem(w) for c in cited for w in _words(c.search_text)}
    return len(words & passage_words) / len(words)


_NEGATION_RE = re.compile(r"\b(?:not|no|never|cannot|none|neither|nor|without)\b|n't\b", re.I)
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def unsupported_negation(sentence: str, question: str, cited: Sequence[Chunk], min_overlap: float = 0.5) -> bool:
    """True if the sentence negates something (a negation the question did not contain) that no cited passage negates.

    Word overlap cannot see polarity: "KeyError will not catch it" reuses the passage's words exactly. A negated
    sentence is accepted only if some negated sentence in the cited passages shares ``min_overlap`` of its words.
    """
    if not _NEGATION_RE.search(sentence) or _NEGATION_RE.search(question.replace("’", "'")):
        return False
    words = {_stem(w) for w in _words(sentence) if w not in _STOP and len(w) > 1}
    if not words:
        return False
    for chunk in cited:
        for part in _SENTENCE_END_RE.split(chunk.text.replace("’", "'")):
            if _NEGATION_RE.search(part):
                if len(words & {_stem(w) for w in _words(part)}) / len(words) >= min_overlap:
                    return False
    return True


_SUFFIXES = (("ies", "y"), ("ied", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", ""))


def _stem(word: str) -> str:
    """Crude inflection folding (returns/return, caches/cache, copies/copy), applied to both sides of a comparison."""
    if not word.isalpha():
        return word
    while len(word) > 3:
        for suffix, replacement in _SUFFIXES:
            if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                word = word[: -len(suffix)] + replacement
                break
        else:
            break
    return word[:-1] if len(word) > 3 and word.endswith("e") else word


_HEADER_RE = re.compile(r"^\s*(?:\[\d+\])?\s*(?:\([^)]*section:[^)]*\))?\s*", re.S)
_WORD_RE = re.compile(r"%\(\w+\)\w|%:?\w|\w+")


def _words(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.lower().replace("’", "'")))


def locate_evidence(evidence: str, question: str, passages: Sequence[Chunk], min_recall: float) -> int | None:
    """Index of the passage the grader's evidence sentence came from, or None if it is not in any passage.

    The grader is asked to copy a sentence verbatim. Small models copy the passage label too, or substitute
    the question's own example (".bashrc" for the passage's ".cshrc"), so the check strips a leading label
    and ignores words the evidence shares with the question; at least ``min_recall`` of the remaining words
    must occur in one passage.
    """
    text = _HEADER_RE.sub("", evidence or "").strip().strip('"')
    words = _words(text) - _words(question)
    if len(text) < 8 or not passages:
        return None
    if not words:  # everything in the evidence also appears in the question: require it verbatim
        squashed = _squash(text).lower()
        return next((i for i, p in enumerate(passages) if squashed in _squash(p.text).lower()), None)
    scores = [len(words & _words(p.text)) / len(words) for p in passages]
    best = max(range(len(passages)), key=scores.__getitem__)
    return best if scores[best] >= min_recall else None
