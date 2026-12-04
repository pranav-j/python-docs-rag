"""Retrieval-only measurement (no LLM): hit@k per category for dense, BM25 and hybrid retrieval.

A question counts as a hit at k when at least one of its gold passages is matched by a chunk in the top k
(see docrag.evaluation for the matching rule); "all gold" requires every gold passage (multi-document questions). Unanswerable questions have no gold passages and are skipped.

Run after ingest.py:  python scripts/retrieval_ablation.py [--config config.toml] [--ks 1 3 6 10] [--out reports/x.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from docrag.config import PROJECT_ROOT, load_settings  # noqa: E402
from docrag.evaluation import gold_hits, load_questions  # noqa: E402
from docrag.models import build_embedder  # noqa: E402
from docrag.retrieval import Retriever  # noqa: E402
from docrag.store import Index  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 3, 6, 10])
    parser.add_argument("--modes", nargs="+", default=["dense", "bm25", "hybrid"])
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None, help="e.g. configs/whole_tables.toml for the chunking ablation")
    args = parser.parse_args()

    settings = load_settings(args.config)
    index = Index.load(Path(settings.paths.index_dir))
    embedder = build_embedder(settings)
    questions = [q for q in load_questions(PROJECT_ROOT / "questions.jsonl") if q["gold_passages"]]
    min_recall = settings.evaluation.gold_min_recall
    report: dict[str, dict] = {"chunking": json.loads(index.meta["chunking"]), "results": {}}

    for mode in args.modes:
        cfg = settings.retrieval.model_copy(update={"mode": mode})
        retriever = Retriever(index, embedder, cfg)
        per_cat: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
        all_gold: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
        first_rank: dict[str, int | None] = {}
        for q in questions:
            ranked = [c.chunk.chunk_id for c in retriever.search(q["question"], k=max(args.ks))]
            for k in args.ks:
                hits = gold_hits(ranked[:k], q["gold_passages"], index.by_id, min_recall)
                per_cat[q["category"]][k].append(int(any(hits)))
                all_gold[q["category"]][k].append(int(all(hits)))
            first_rank[q["id"]] = next((r for r in range(1, len(ranked) + 1)
                                        if any(gold_hits(ranked[:r], q["gold_passages"], index.by_id, min_recall))), None)
        table = {cat: {k: f"{sum(v)}/{len(v)}" for k, v in ks.items()} for cat, ks in per_cat.items()}
        overall = {k: f"{sum(sum(ks[k]) for ks in per_cat.values())}/{len(questions)}" for k in args.ks}
        all_table = {cat: {k: f"{sum(v)}/{len(v)}" for k, v in ks.items()} for cat, ks in all_gold.items()}
        report["results"][mode] = {"per_category": table, "overall": overall, "all_gold_per_category": all_table,
                                   "first_gold_rank": first_rank}
        print(f"\n{mode}: overall hit@k {overall}")
        for cat, row in table.items():
            print(f"  {cat:18s} " + "  ".join(f"@{k}: {v}" for k, v in row.items()))
        print("  all gold passages, multi_document: " + "  ".join(f"@{k}: {v}" for k, v in all_table.get("multi_document", {}).items()))
        print("  first gold rank:", {q: r for q, r in first_rank.items()})

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
