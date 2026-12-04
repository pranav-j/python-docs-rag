"""API input validation and status codes, with the workflow replaced by fakes (no Ollama needed)."""
from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from docrag import api
from tests.conftest import ScriptedLLM

GOOD_GRADE = {"evidence": "Copy this file or directory tree to the given target.", "relevant": [1], "answered": True, "missing": ""}
GOOD_ANSWER = {"answerable": True, "answer": "`Path.copy()` copies this file or directory tree to the given target.", "citations": [1]}


@pytest.fixture
def client(monkeypatch, make_workflow, settings):
    llm = ScriptedLLM({"GRADE": lambda p: GOOD_GRADE, "ANSWER": lambda p: GOOD_ANSWER,
                       "VERIFY": lambda p: {"unsupported": []}})
    wf = make_workflow(llm)
    wf.warm_up = lambda: None
    monkeypatch.setattr(api, "build_workflow", lambda s, check_models=False: wf)
    with TestClient(api.create_app(settings)) as c:
        yield c


def test_documents_lists_index(client):
    r = client.get("/documents")
    assert r.status_code == 200
    assert r.json()[0] == {"doc": "pathlib", "release": "3.15.2", "url": "https://x/pathlib.html", "chunk_count": 3,
                           "ingested_utc": "now"}


def test_query_returns_result_fields(client):
    r = client.post("/query", json={"question": "How do I copy a directory tree?"})
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"request_id", "answer", "refused", "citations", "retrieved", "retained", "verified",
                         "retries", "termination", "latency_s"}
    assert body["termination"] == "answered" and body["citations"][0]["chunk_id"] == "pathlib::pathlib.Path.copy"
    assert r.headers["X-Request-ID"] == body["request_id"]


def test_refusal_is_200(client, monkeypatch):
    wf = client.app.state.runtime.workflow
    wf.s.llm.replies["GRADE"] = lambda p: {"evidence": "", "relevant": [], "answered": False, "missing": "x"}
    r = client.post("/query", json={"question": "How do I change directory?"})
    assert r.status_code == 200 and r.json()["refused"] is True


@pytest.mark.parametrize("payload,status", [
    ({"question": ""}, 422), ({"question": "   "}, 422), ({}, 422), ({"question": 42}, 422),
    ({"question": "ok", "extra": 1}, 422), ({"question": "x" * 1001}, 422),
])
def test_invalid_questions_are_422(client, payload, status):
    assert client.post("/query", json=payload).status_code == status


def test_wrong_content_type_is_415(client):
    r = client.post("/query", content="question=hi", headers={"Content-Type": "application/x-www-form-urlencoded"})
    assert r.status_code == 415 and r.json()["error"] == "unsupported_media_type"


def test_malformed_json_is_400(client):
    r = client.post("/query", content="{not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 400


def test_huge_body_is_413(client):
    r = client.post("/query", content='{"question": "' + "x" * 70000 + '"}', headers={"Content-Type": "application/json"})
    assert r.status_code == 413


def test_model_unavailable_is_503(client):
    from docrag.models import ModelUnavailable

    def down(prompt):
        raise ModelUnavailable("Ollama is not reachable")
    client.app.state.runtime.workflow.s.llm.replies["GRADE"] = down
    r = client.post("/query", json={"question": "How do I copy?"})
    assert r.status_code == 503 and r.json()["error"] == "model_unavailable"


def test_hard_timeout_is_504_with_a_body(client, monkeypatch):
    runtime = client.app.state.runtime
    monkeypatch.setattr(runtime.workflow, "run", lambda q, b: time.sleep(2))
    settings = runtime.settings
    monkeypatch.setattr(runtime, "settings", settings)
    object.__setattr__(settings.api, "request_timeout_s", 0.2)
    r = client.post("/query", json={"question": "slow"})
    assert r.status_code == 504 and r.json()["termination"] == "timeout"


def test_missing_index_is_503(monkeypatch, settings):
    def no_index(s, check_models=False):
        raise FileNotFoundError("no index; run ingest.py")
    monkeypatch.setattr(api, "build_workflow", no_index)
    with TestClient(api.create_app(settings)) as c:
        assert c.get("/documents").status_code == 503
        assert c.post("/query", json={"question": "hi"}).status_code == 503


def test_client_request_id_is_echoed_only_if_it_is_a_plain_token(client):
    ok = client.post("/query", json={"question": "copy?"}, headers={"X-Request-ID": "abc-123"})
    assert ok.json()["request_id"] == "abc-123"
    bad = client.post("/query", json={"question": "copy?"}, headers={"X-Request-ID": "x" * 500})
    assert bad.json()["request_id"] != "x" * 500 and len(bad.json()["request_id"]) == 32
