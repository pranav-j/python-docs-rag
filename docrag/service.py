"""Wiring shared by the API and the evaluation: load the index, build the models, compile the graph once."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from docrag.config import Settings
from docrag.graph import RAGState, Services, Workflow
from docrag.models import build_embedder, build_llm
from docrag.retrieval import Retriever
from docrag.store import Index


def build_workflow(settings: Settings, check_models: bool = True) -> Workflow:
    """Load the index and compile the graph. Raises FileNotFoundError (no index) or ModelUnavailable."""
    index = Index.load(Path(settings.paths.index_dir))
    embedder, llm = build_embedder(settings), build_llm(settings)
    if check_models:
        embedder.check()
        llm.check()
    indexed_model = index.meta.get("embedding_model")
    if indexed_model != embedder.name:
        raise RuntimeError(f"index was built with {indexed_model}, config uses {embedder.name}; re-run ingest.py")
    return Workflow(Services(settings, index, Retriever(index, embedder, settings.retrieval), llm, embedder))


def result_fields(state: RAGState, index: Index) -> dict[str, Any]:
    """The results.jsonl / POST /query fields (without id, request_id and latency)."""
    return {
        "answer": state["answer"],
        "refused": state["refused"],
        "citations": [{"doc": index.by_id[c].doc, "location": index.by_id[c].url, "chunk_id": c}
                      for c in state["citations"]],
        "retrieved": state["retrieved"],
        "retained": state["retained"],
        "verified": state["verified"],
        "retries": state["retries"],
        "termination": state["termination"],
    }
