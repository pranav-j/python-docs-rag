"""Run every question in questions.jsonl through the workflow; write results.jsonl and a metrics summary.

    python evaluate.py [--config config.toml] [--ids q01 q17] [--tag cpu4]

Outputs (paths from config.toml):
* results.jsonl: one row per question, in the schema of the brief (section 6);
* reports/eval_traces<tag>.jsonl: the per-node trace of every question, for failure analysis;
* reports/eval_summary<tag>.json: retrieval hit rates, refusal counts and latency, computed below.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from docrag.config import PROJECT_ROOT, load_settings
from docrag.evaluation import gold_hits, load_questions
from docrag.service import build_workflow, result_fields

ANSWERABLE = ("single_passage", "table_lookup", "multi_document", "version_dependent")


def summarise(rows: list[dict[str, Any]], questions: dict[str, dict[str, Any]], wf, min_recall: float) -> dict[str, Any]:
    by_id = wf.s.index.by_id
    top_k = wf.cfg.retrieval.top_k
    per_cat: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        q = questions[r["id"]]
        c = per_cat[q["category"]]
        c["n"] += 1
        if q["gold_passages"]:
            c["hit_first_attempt"] += any(gold_hits(r["retrieved"][:top_k], q["gold_passages"], by_id, min_recall))
            c["hit_retrieved"] += any(gold_hits(r["retrieved"], q["gold_passages"], by_id, min_recall))
            c["hit_retained"] += any(gold_hits(r["retained"], q["gold_passages"], by_id, min_recall))
            c["all_gold_retained"] += all(gold_hits(r["retained"], q["gold_passages"], by_id, min_recall))
            c["cited_gold"] += any(gold_hits([x["chunk_id"] for x in r["citations"]], q["gold_passages"], by_id, min_recall))
        c["refused"] += r["refused"]
        c["verified"] += bool(r["verified"])
    latencies = sorted(r["latency_s"] for r in rows)
    answerable = [r for r in rows if questions[r["id"]]["category"] in ANSWERABLE]
    unanswerable = [r for r in rows if questions[r["id"]]["category"] == "unanswerable"]
    return {
        "k_first_attempt": top_k,
        "per_category": {cat: dict(c) for cat, c in per_cat.items()},
        "unanswerable_refused": f"{sum(r['refused'] for r in unanswerable)}/{len(unanswerable)}",
        "answerable_wrongly_refused": f"{sum(r['refused'] for r in answerable)}/{len(answerable)}",
        "terminations": dict(Counter(r["termination"] for r in rows)),
        "latency_s": {
            "median": round(statistics.median(latencies), 2),
            "p95": round(latencies[min(len(latencies) - 1, round(0.95 * (len(latencies) - 1)))], 2),
            "max": round(latencies[-1], 2),
        },
        "llm": {k: v for k, v in wf.cfg.llm.model_dump().items() if k in ("model", "options")},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the workflow on questions.jsonl")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--ids", nargs="*", default=None, help="only these question ids (does not write results.jsonl)")
    parser.add_argument("--tag", default="", help="suffix for the report files, e.g. a configuration name")
    args = parser.parse_args()

    settings = load_settings(args.config)
    wf = build_workflow(settings)
    questions = {q["id"]: q for q in load_questions(Path(settings.evaluation.questions))}
    selected = [q for qid, q in questions.items() if not args.ids or qid in args.ids]

    # Untimed warm-up: load the models and cache the shared system prompt, as the API does at startup.
    wf.warm_up()

    rows, traces = [], []
    for q in selected:
        start = time.perf_counter()
        state = wf.run(q["question"])
        latency = round(time.perf_counter() - start, 3)
        rows.append({"id": q["id"], **result_fields(state, wf.s.index), "latency_s": latency})
        traces.append({"id": q["id"], "category": q["category"], "queries": state["queries"], "evidence": state["evidence"],
                       "missing": state["missing"], "issues": state["issues"], "trace": state["trace"]})
        print(f"{q['id']} {q['category']:17s} {state['termination']:20s} verified={state['verified']!s:5s} "
              f"retries={state['retries']} {latency:6.1f}s", flush=True)

    reports = PROJECT_ROOT / "reports"
    reports.mkdir(exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    if not args.ids:
        Path(settings.evaluation.results).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (reports / f"eval_traces{tag}.jsonl").write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in traces))
    summary = summarise(rows, questions, wf, settings.evaluation.gold_min_recall)
    (reports / f"eval_summary{tag}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("unanswerable_refused", "answerable_wrongly_refused", "terminations", "latency_s")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
