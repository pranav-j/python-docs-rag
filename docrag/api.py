"""FastAPI service: POST /query runs the workflow, GET /documents lists the indexed documents.

    python -m docrag.api            (host and port from config.toml)

Status codes
* 200: an answer or a refusal (``refused: true``); a run stopped by its deadline is a refusal with
  ``termination: "timeout"``.
* 400 malformed JSON; 415 not ``application/json``; 413 body over the size limit; 422 invalid question
  (missing, empty, too long, or extra fields).
* 503: the index is not built, or Ollama / the configured model is not available.
* 504: the hard request timeout fired before the workflow returned (a backstop; the workflow's own
  deadline is shorter and normally ends the run first).
* 500: anything unexpected, as JSON without a stack trace.

The graph is compiled once at startup. Startup only loads the index, so /documents answers within
seconds; a background task then loads the LLM and caches the shared system prompt. Questions run one
at a time: on a 4-core CPU, parallel generation would only slow every request and evict the prompt cache.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from docrag.config import Settings, load_settings
from docrag.graph import Workflow
from docrag.models import ModelUnavailable
from docrag.service import build_workflow, result_fields

log = logging.getLogger("docrag.api")
REQUEST_ID_RE = re.compile(r"[A-Za-z0-9_.-]{1,64}")  # a client-supplied id is echoed only if it is a plain token


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str

    @field_validator("question")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("question must not be empty")
        return v.strip()


class Citation(BaseModel):
    doc: str
    location: str
    chunk_id: str


class QueryResponse(BaseModel):
    request_id: str
    answer: str
    refused: bool
    citations: list[Citation]
    retrieved: list[str]
    retained: list[str]
    verified: bool | None
    retries: int
    termination: str
    latency_s: float


class DocumentOut(BaseModel):
    doc: str
    release: str
    url: str
    chunk_count: int
    ingested_utc: str


class Runtime:
    """What the endpoints share: settings, the compiled workflow (or why it is missing), one-at-a-time lock."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.workflow: Workflow | None = None
        self.load_error: str | None = None
        self.lock = asyncio.Semaphore(1)
        self.warm = False

    def load(self) -> None:
        try:
            self.workflow = build_workflow(self.settings, check_models=False)
        except (FileNotFoundError, RuntimeError) as exc:
            self.load_error = str(exc)
            log.error("index not available: %s", exc)

    async def warm_up(self) -> None:
        if self.workflow is None:
            return
        try:
            async with self.lock:
                await asyncio.to_thread(self.workflow.warm_up)
            self.warm = True
            log.info("models loaded and system prompt cached")
        except ModelUnavailable as exc:
            log.error("warm-up failed: %s", exc)


def error(status: int, code: str, detail: str, request_id: str | None = None) -> JSONResponse:
    body: dict[str, Any] = {"error": code, "detail": detail}
    if request_id:
        body["request_id"] = request_id
    return JSONResponse(status_code=status, content=body, headers={"X-Request-ID": request_id} if request_id else None)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    runtime = Runtime(settings)
    traces = Path(settings.paths.traces_dir)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        runtime.load()
        task = asyncio.create_task(runtime.warm_up())
        yield
        task.cancel()

    app = FastAPI(title="Python docs RAG", version="1.0", lifespan=lifespan)
    app.state.runtime = runtime

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception) -> JSONResponse:
        log.exception("unexpected error")
        return error(500, "internal_error", "unexpected server error; see the server log",
                     request.headers.get("X-Request-ID"))

    @app.get("/documents", response_model=list[DocumentOut])
    async def documents() -> Any:
        if runtime.workflow is None:
            return error(503, "index_unavailable", runtime.load_error or "index not loaded")
        return [DocumentOut(doc=d.doc, release=d.release, url=d.url, chunk_count=d.chunk_count,
                            ingested_utc=d.ingested_utc) for d in runtime.workflow.s.index.documents]

    @app.post("/query", response_model=QueryResponse)
    async def query(request: Request) -> Any:
        supplied = request.headers.get("X-Request-ID", "")
        request_id = supplied if REQUEST_ID_RE.fullmatch(supplied) else uuid.uuid4().hex
        if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
            return error(415, "unsupported_media_type", "send the question as application/json", request_id)
        body = await request.body()
        if len(body) > settings.api.max_body_bytes:
            return error(413, "body_too_large", f"request body over {settings.api.max_body_bytes} bytes", request_id)
        try:
            payload = json.loads(body)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return error(400, "invalid_json", "request body is not valid JSON", request_id)
        try:
            req = QueryRequest.model_validate(payload)
        except ValidationError as exc:
            detail = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'body'}: {e['msg']}" for e in exc.errors())
            return error(422, "invalid_request", detail, request_id)
        if len(req.question) > settings.api.max_question_chars:
            return error(422, "invalid_request",
                         f"question: longer than {settings.api.max_question_chars} characters", request_id)
        if runtime.workflow is None:
            return error(503, "index_unavailable", runtime.load_error or "index not loaded", request_id)
        wf = runtime.workflow

        start = time.perf_counter()
        try:
            async with asyncio.timeout(settings.api.request_timeout_s):
                async with runtime.lock:  # waiting for the lock counts against the timeout
                    budget = settings.graph.deadline_s - (time.perf_counter() - start)
                    state = await asyncio.to_thread(wf.run, req.question, max(budget, 1.0))
        except TimeoutError:
            return JSONResponse(status_code=504, headers={"X-Request-ID": request_id}, content={
                "error": "timeout", "request_id": request_id, "refused": True, "termination": "timeout",
                "detail": f"no result within {settings.api.request_timeout_s} s"})
        except ModelUnavailable as exc:
            return error(503, "model_unavailable", str(exc), request_id)
        latency = round(time.perf_counter() - start, 3)

        traces.mkdir(parents=True, exist_ok=True)
        with (traces / "requests.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"request_id": request_id, "question": req.question, "termination": state["termination"],
                                 "latency_s": latency, "trace": state["trace"]}, ensure_ascii=False) + "\n")
        return JSONResponse(headers={"X-Request-ID": request_id}, content=QueryResponse(
            request_id=request_id, latency_s=latency, **result_fields(state, wf.s.index)).model_dump())

    return app


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = load_settings()
    uvicorn.run(create_app(settings), host=settings.api.host, port=settings.api.port)


if __name__ == "__main__":
    main()
