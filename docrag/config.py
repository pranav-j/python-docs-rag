"""Typed access to config.toml. Every field is required, so the file is the single source of values."""
from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "config.toml"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PathsConfig(_Strict):
    corpus_dir: Path
    manifest: Path
    index_dir: Path
    traces_dir: Path


class ChunkingConfig(_Strict):
    max_chars: int = Field(gt=200)
    table_rows_per_chunk: int = Field(ge=0)


class EmbeddingsConfig(_Strict):
    provider: Literal["ollama"]
    model: str
    document_prefix: str
    query_prefix: str
    batch_size: int = Field(gt=0)
    timeout_s: float = Field(gt=0)
    options: dict[str, Any]


class LLMConfig(_Strict):
    provider: Literal["ollama"]
    model: str
    timeout_s: float = Field(gt=0)
    keep_alive: str
    grade_max_tokens: int = Field(gt=0)
    answer_max_tokens: int = Field(gt=0)
    verify_max_tokens: int = Field(gt=0)
    options: dict[str, Any]


class OllamaConfig(_Strict):
    base_url: str


class RetrievalConfig(_Strict):
    mode: Literal["hybrid", "dense", "bm25"]
    bm25_k1: float = Field(gt=0)
    bm25_b: float = Field(ge=0, le=1)
    dense_candidates: int = Field(gt=0)
    bm25_candidates: int = Field(gt=0)
    rrf_k: int = Field(gt=0)
    top_k: int = Field(gt=0)


class GraphConfig(_Strict):
    max_retrieval_retries: int = Field(ge=0, le=5)
    max_generation_attempts: int = Field(ge=1, le=5)
    on_unverified: Literal["disclose", "refuse"]
    evidence_min_recall: float = Field(gt=0, le=1)
    lexical_support: float = Field(gt=0, le=1)
    llm_verify: bool
    deadline_s: float = Field(gt=0)
    recursion_limit: int = Field(gt=0)


class APIConfig(_Strict):
    host: str
    port: int
    max_question_chars: int = Field(gt=0)
    max_body_bytes: int = Field(gt=0)
    request_timeout_s: float = Field(gt=0)


class EvaluationConfig(_Strict):
    gold_min_recall: float = Field(gt=0, le=1)
    questions: Path
    results: Path


class Settings(_Strict):
    paths: PathsConfig
    chunking: ChunkingConfig
    embeddings: EmbeddingsConfig
    llm: LLMConfig
    ollama: OllamaConfig
    retrieval: RetrievalConfig
    graph: GraphConfig
    api: APIConfig
    evaluation: EvaluationConfig


def load_settings(path: Path | None = None) -> Settings:
    """Load and validate the config; relative paths are resolved against the project root."""
    path = Path(path or os.environ.get("DOCRAG_CONFIG", DEFAULT_CONFIG)).resolve()
    with path.open("rb") as fh:
        raw = tomllib.load(fh)
    raw["paths"] = {k: str((PROJECT_ROOT / v).resolve()) for k, v in raw["paths"].items()}
    for key in ("questions", "results"):
        raw["evaluation"][key] = str((PROJECT_ROOT / raw["evaluation"][key]).resolve())
    return Settings.model_validate(raw)
