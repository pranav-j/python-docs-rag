"""Write the compiled LangGraph workflow as Mermaid to docs/graph.mmd (offline: no image service is called).

    uv run python scripts/render_graph.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from docrag.config import load_settings  # noqa: E402
from docrag.graph import Services, Workflow  # noqa: E402


def main() -> None:
    settings = load_settings()
    # Compiling the graph needs only the settings; the index and models are used when nodes run.
    workflow = Workflow(Services(settings, index=None, retriever=None, llm=None, embedder=None))  # type: ignore[arg-type]
    out = ROOT / "docs" / "graph.mmd"
    out.parent.mkdir(exist_ok=True)
    out.write_text(workflow.mermaid(), encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
