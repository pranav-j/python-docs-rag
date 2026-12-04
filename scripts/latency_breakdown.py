"""Per-node latency and token counts from an evaluation's traces (the numbers behind report section 4).

    uv run python scripts/latency_breakdown.py reports/eval_traces_cpu3.jsonl [--out reports/latency_cpu3.json]

Token counts are Ollama's prompt_eval_count, which includes the cached system prompt; the new tokens a
call actually reads are roughly prompt_tokens minus the system prompt's length (printed at the top).
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def pct(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("traces", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.traces.read_text().splitlines() if line.strip()]

    per_node: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    calls_per_request, paths = [], Counter()
    for r in rows:
        calls = 0
        for e in r["trace"]:
            node = per_node[e["node"]]
            node["seconds"].append(e["seconds"])
            if "prompt_tokens" in e:
                calls += 1
                node["prompt_tokens"].append(e["prompt_tokens"])
                node["output_tokens"].append(e["output_tokens"])
        calls_per_request.append(calls)
        paths[" > ".join(e["node"] for e in r["trace"])] += 1

    summary = {
        "requests": len(rows),
        "llm_calls_per_request": {"median": statistics.median(calls_per_request), "max": max(calls_per_request),
                                  "distribution": dict(sorted(Counter(calls_per_request).items()))},
        "nodes": {
            name: {"runs": len(v["seconds"]),
                   "seconds_median": round(statistics.median(v["seconds"]), 2),
                   "seconds_p95": round(pct(v["seconds"], 0.95), 2),
                   **({"prompt_tokens_median": statistics.median(v["prompt_tokens"]),
                       "output_tokens_median": statistics.median(v["output_tokens"])} if v["prompt_tokens"] else {})}
            for name, v in per_node.items()
        },
        "paths": dict(paths.most_common()),
    }
    print(json.dumps(summary, indent=1))
    if args.out:
        args.out.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
