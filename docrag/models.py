"""Model interfaces and their local implementations.

The rest of the system depends only on the ``Embedder`` and ``LLM`` protocols. Which class implements
them, and with which model, comes from config.toml (``build_embedder`` / ``build_llm``), so swapping a
model or a backend is a configuration change. Ollama is the committed default: it serves both models
from local files and needs no network once the models are pulled.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Protocol, Sequence

import httpx
import numpy as np

from docrag.config import Settings


class ModelUnavailable(RuntimeError):
    """The model backend cannot be reached, or the configured model is not installed (API: 503)."""


class ModelTimeout(RuntimeError):
    """A model call exceeded its configured timeout."""


@dataclass(frozen=True)
class Completion:
    text: str
    prompt_tokens: int          # tokens the model had to evaluate (excludes any reused prefix cache)
    output_tokens: int
    seconds: float


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...
    def check(self) -> None: ...


class LLM(Protocol):
    name: str

    def complete(self, system: str, prompt: str, *, max_tokens: int, schema: dict[str, Any] | None = None,
                 timeout_s: float | None = None) -> Completion: ...
    def check(self) -> None: ...


class _OllamaClient:
    def __init__(self, base_url: str, model: str, timeout_s: float) -> None:
        self.model = model
        self._http = httpx.Client(base_url=base_url, timeout=timeout_s)

    def _post(self, path: str, payload: dict[str, Any], timeout_s: float | None = None) -> dict[str, Any]:
        timeout = httpx.Timeout(timeout_s) if timeout_s is not None else self._http.timeout
        try:
            resp = self._http.post(path, json=payload, timeout=timeout)
        except httpx.TimeoutException as exc:
            raise ModelTimeout(f"{self.model}: no response within {timeout.read} s") from exc
        except httpx.TransportError as exc:
            raise ModelUnavailable(f"Ollama is not reachable at {self._http.base_url}: {exc}") from exc
        if resp.status_code == 404:
            raise ModelUnavailable(f"model {self.model!r} is not available in Ollama (run `ollama pull {self.model}`)")
        if resp.status_code >= 400:
            raise ModelUnavailable(f"Ollama returned {resp.status_code}: {resp.text[:200]}")
        return resp.json()

    def check(self) -> None:
        """Fail fast if Ollama is down or the model has not been pulled."""
        try:
            tags = self._http.get("/api/tags").json()
        except httpx.HTTPError as exc:
            raise ModelUnavailable(f"Ollama is not reachable at {self._http.base_url}: {exc}") from exc
        names = {m["name"] for m in tags.get("models", [])} | {m["name"].removesuffix(":latest") for m in tags.get("models", [])}
        if self.model not in names:
            raise ModelUnavailable(f"model {self.model!r} is not installed in Ollama (run `ollama pull {self.model}`)")


class OllamaEmbedder(_OllamaClient):
    def __init__(self, settings: Settings) -> None:
        cfg = settings.embeddings
        super().__init__(settings.ollama.base_url, cfg.model, cfg.timeout_s)
        self.name = f"ollama:{cfg.model}"
        self._doc_prefix, self._query_prefix = cfg.document_prefix, cfg.query_prefix
        self._batch = cfg.batch_size
        self._options = dict(cfg.options)

    def _embed(self, texts: Sequence[str]) -> np.ndarray:
        vectors = []
        for i in range(0, len(texts), self._batch):
            out = self._post("/api/embed", {"model": self.model, "input": list(texts[i:i + self._batch]),
                                            "truncate": True, "options": self._options})
            vectors.extend(out["embeddings"])
        arr = np.asarray(vectors, dtype=np.float32)
        return arr / np.linalg.norm(arr, axis=1, keepdims=True)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._embed([self._doc_prefix + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([self._query_prefix + text])[0]


class OllamaLLM(_OllamaClient):
    def __init__(self, settings: Settings) -> None:
        cfg = settings.llm
        super().__init__(settings.ollama.base_url, cfg.model, cfg.timeout_s)
        self.name = f"ollama:{cfg.model}"
        self._options = dict(cfg.options)
        self._keep_alive = cfg.keep_alive

    def complete(self, system: str, prompt: str, *, max_tokens: int, schema: dict[str, Any] | None = None,
                 timeout_s: float | None = None) -> Completion:
        start = time.perf_counter()
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "stream": False,
            "keep_alive": self._keep_alive,
            "options": {**self._options, "num_predict": max_tokens},
        }
        if schema is not None:
            payload["format"] = schema  # Ollama constrains decoding to this JSON schema
        out = self._post("/api/chat", payload, timeout_s)
        return Completion(
            text=out["message"]["content"],
            prompt_tokens=int(out.get("prompt_eval_count", 0)),
            output_tokens=int(out.get("eval_count", 0)),
            seconds=time.perf_counter() - start,
        )


_EMBEDDERS = {"ollama": OllamaEmbedder}
_LLMS = {"ollama": OllamaLLM}


def build_embedder(settings: Settings) -> Embedder:
    return _EMBEDDERS[settings.embeddings.provider](settings)


def build_llm(settings: Settings) -> LLM:
    return _LLMS[settings.llm.provider](settings)
