"""Fixtures: a tiny in-memory index and scripted fake models, so the graph runs without Ollama."""
from __future__ import annotations

import json
from typing import Any, Callable

import numpy as np
import pytest

from docrag.chunking import Chunk
from docrag.config import Settings, load_settings
from docrag.graph import Services, Workflow
from docrag.models import Completion
from docrag.retrieval import Retriever
from docrag.store import DocumentInfo, Index


def make_chunk(cid: str, text: str, doc: str = "pathlib") -> Chunk:
    return Chunk(chunk_id=f"{doc}::{cid}", doc=doc, release="3.15.2", anchor=cid, url=f"https://x/{doc}.html#{cid}",
                 kind="api", title=cid, section_path=["Top", "Section"], section_ids=["top", cid], text=text)


CHUNKS = [
    make_chunk("pathlib.Path.copy", "Path.copy(target)\nCopy this file or directory tree to the given target."),
    make_chunk("pathlib.Path.move", "Path.move(target)\nMove this file or directory tree to the given target."),
    make_chunk("pathlib.Path.cwd", "Path.cwd()\nReturn a new path object representing the current directory."),
]


class FakeEmbedder:
    name = "fake:embedder"

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.ones((len(texts), 4), dtype=np.float32) / 2.0

    def embed_query(self, text: str) -> np.ndarray:
        return np.ones(4, dtype=np.float32) / 2.0

    def check(self) -> None:
        pass


class ScriptedLLM:
    """Answers each task (GRADE / ANSWER / VERIFY) with a function of the prompt; counts the calls."""

    name = "fake:llm"

    def __init__(self, replies: dict[str, Callable[[str], Any]]) -> None:
        self.replies = replies
        self.calls: list[str] = []

    def complete(self, system: str, prompt: str, *, max_tokens: int, schema: dict | None = None,
                 timeout_s: float | None = None) -> Completion:
        task = next(t for t in ("GRADE", "ANSWER", "VERIFY", "none") if f"Task: {t}" in prompt)
        self.calls.append(task)
        out = self.replies.get(task, lambda p: {})(prompt)
        text = out if isinstance(out, str) else json.dumps(out)
        return Completion(text=text, prompt_tokens=1, output_tokens=1, seconds=0.0)

    def check(self) -> None:
        pass


@pytest.fixture
def settings() -> Settings:
    return load_settings()


@pytest.fixture
def index() -> Index:
    docs = [DocumentInfo("pathlib", "pathlib.html", "https://x/pathlib.html", "3.15.2", "0", len(CHUNKS), "now")]
    matrix = FakeEmbedder().embed_documents([c.text for c in CHUNKS])
    return Index(docs, list(CHUNKS), matrix, {"embedding_model": FakeEmbedder.name, "embedding_dim": "4"})


@pytest.fixture
def make_workflow(settings: Settings, index: Index) -> Callable[..., Workflow]:
    def build(llm: ScriptedLLM, **graph_overrides: Any) -> Workflow:
        cfg = settings.model_copy(update={"graph": settings.graph.model_copy(update=graph_overrides)})
        emb = FakeEmbedder()
        return Workflow(Services(cfg, index, Retriever(index, emb, cfg.retrieval), llm, emb))
    return build
