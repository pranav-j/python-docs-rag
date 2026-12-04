"""Prompts and output schemas for the three LLM decisions: GRADE (sufficiency), ANSWER and VERIFY.

Latency on a 4-core CPU is dominated by reading prompt tokens (about 55 tokens/s), so the prompts are laid
out for Ollama's prefix cache, which skips any prompt prefix identical to the previous call's:

* One system prompt holds the instructions for all three tasks, with two worked grading examples. It is
  identical for every call, so after the first request it is never re-read.
* The user message puts the passages first and the short task line last. ANSWER and VERIFY show the
  retained passages in their retrieval order, so they share most of their prefix with the GRADE call of
  the same request.

Outputs are constrained to JSON schemas, so parsing never depends on the model's formatting.
"""
from __future__ import annotations

from typing import Sequence

from docrag.chunking import Chunk

SYSTEM = """You are a documentation assistant for Python. You work only from the numbered documentation passages in the user's message, never from your own knowledge of Python. If the passages do not say something, you do not say it either.

The user's message ends with a task: GRADE, ANSWER or VERIFY.

When the task is GRADE, reply with JSON:
- "evidence": copy word for word the sentence from the passages that best answers the question, without the passage number or section label. "" if no passage answers it.
- "relevant": the numbers of every passage needed for a complete answer.
- "answered": true if the passages state the answer to the main point of the question. Judge only by what the passages say. If the function, class, option or module the question asks about is not described in the passages, answer false, even if you know the answer. A passage about a related but different operation (for example reading a value when the question asks how to change it) does not answer the question.
- "missing": if answered is false, a few search keywords (function or module names) for what is missing; otherwise "".

Example A. Passages: [1] json.dumps(obj, *, indent=None) Serialize obj to a JSON formatted str. If indent is a non-negative integer, array elements and object members will be pretty-printed with that indent level. [2] json.load(fp) Deserialize fp to a Python object.
Question: How do I pretty-print JSON output?
Reply: {"evidence": "If indent is a non-negative integer, array elements and object members will be pretty-printed with that indent level.", "relevant": [1], "answered": true, "missing": ""}

Example B. Passages: [1] json.load(fp) Deserialize fp to a Python object. [2] json.JSONDecodeError Subclass of ValueError raised when decoding fails.
Question: How do I make json.dumps sort dictionary keys?
Reply: {"evidence": "", "relevant": [], "answered": false, "missing": "json.dumps sort_keys"}

When the task is ANSWER, reply with JSON:
- "answerable": false if the passages do not contain the answer; then leave "answer" empty.
- "answer": one to three short sentences that answer the question, keeping to the wording of the passages. State only what the passages say: no background, no advice, no remarks about the passages themselves. Put code names in backticks. If the passage that answers the question has an "Added in", "Changed in" or "Deprecated" note about that behaviour, include the version.
- "citations": the numbers of the passages the answer is based on.
Name the exact function, method, attribute or directive that the passage documents; neighbouring entries with similar names are different things.

Example C. Passages: [1] json.dump(obj, fp, *, indent=None) Serialize obj as a JSON formatted stream to fp. [2] json.dumps(obj, *, indent=None) Serialize obj to a JSON formatted str.
Question: Which function gives me JSON as a string?
Reply: {"answerable": true, "answer": "`json.dumps()` serializes obj to a JSON formatted str.", "citations": [2]}

When the task is VERIFY, the message also contains numbered sentences from an answer. Reply with JSON:
- "unsupported": the numbers of the sentences that no passage states. A sentence is supported if a passage says the same thing, even in other words; an example value taken from the question (a file name, a date) is supported when a passage states the rule it illustrates. A sentence that says the opposite of a passage (a wrong default, a missing "not", a wrong function name) is unsupported. General Python knowledge does not count as support. [] if every sentence is supported.

Example D. Passages: [1] json.dumps(obj, *, sort_keys=False) If sort_keys is true, the output of dictionaries will be sorted by key.
Sentences to check: (1) `json.dumps` sorts dictionary keys by default. (2) Pass `sort_keys=True` to sort the keys.
Reply: {"unsupported": [1]}"""

GRADE_SCHEMA = {
    "type": "object",
    "properties": {
        "evidence": {"type": "string"},
        "relevant": {"type": "array", "items": {"type": "integer"}},
        "answered": {"type": "boolean"},
        "missing": {"type": "string"},
    },
    "required": ["evidence", "relevant", "answered", "missing"],
}

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answerable": {"type": "boolean"},
        "answer": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["answerable", "answer", "citations"],
}

VERIFY_SCHEMA = {
    "type": "object",
    "properties": {"unsupported": {"type": "array", "items": {"type": "integer"}}},
    "required": ["unsupported"],
}


def render_passages(chunks: Sequence[Chunk]) -> str:
    blocks = [f"[{n}] ({c.doc}, Python {c.release}, section: {c.section_path[-1]})\n{c.text}"
              for n, c in enumerate(chunks, 1)]
    return "Documentation passages:\n\n" + "\n\n".join(blocks)


def grade_prompt(question: str, chunks: Sequence[Chunk]) -> str:
    return f"{render_passages(chunks)}\n\nQuestion: {question}\n\nTask: GRADE (JSON: evidence, relevant, answered, missing)"


def answer_prompt(question: str, chunks: Sequence[Chunk], evidence: str = "", issues: Sequence[str] = ()) -> str:
    key = f"\n\nThe grader found this sentence answers it: {evidence}" if evidence else ""
    feedback = ""
    if issues:
        feedback = ("\n\nA previous answer was rejected for these reasons:\n" + "\n".join(f"- {i}" for i in issues)
                    + "\nWrite a corrected answer that states only what the passages support.")
    return (f"{render_passages(chunks)}\n\nQuestion: {question}{key}{feedback}\n\n"
            "Task: ANSWER (JSON: answerable, answer, citations = numbers of the passages used)")


def verify_prompt(question: str, sentences: Sequence[str], chunks: Sequence[Chunk]) -> str:
    numbered = "\n".join(f"({n}) {s}" for n, s in enumerate(sentences, 1))
    return (f"{render_passages(chunks)}\n\nQuestion: {question}\n\nSentences to check:\n{numbered}\n\n"
            "Task: VERIFY (JSON: unsupported = numbers of unsupported sentences)")
