from __future__ import annotations

from collections.abc import Iterator
from typing import Any
from uuid import UUID, uuid4

import psycopg
import pytest
from app.db import open_pool
from app.main import app
from app.repositories import get_default_collection
from fastapi.testclient import TestClient

from tests.helpers_ask import (
    ScriptedLLM,
    analysis_ok,
    draft_answered,
    grade_sufficient,
    make_chunk,
    verify_pass,
)

pytestmark = pytest.mark.integration


@pytest.fixture
def api_client(
    db_conn: psycopg.Connection,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[TestClient]:
    open_pool()
    monkeypatch.setenv("GEMINI_API_KEY", "sk-test")
    monkeypatch.setenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    monkeypatch.setenv("LLM_FAST_MODEL", "fast-model")
    monkeypatch.setenv("LLM_ANSWER_MODEL", "answer-model")
    monkeypatch.setenv("LLM_JUDGE_MODEL", "judge-model")
    from app.config import get_settings

    get_settings.cache_clear()
    llm = ScriptedLLM(
        [analysis_ok(), grade_sufficient(), draft_answered(), verify_pass()]
    )
    monkeypatch.setattr(
        "app.agent.service.LLMClient.from_settings",
        classmethod(lambda cls, *args, **kwargs: llm),
    )

    def fake_retrieve(collection_id, query, **kwargs):
        return [make_chunk(collection_id=collection_id)]

    monkeypatch.setattr("app.retrieval.service.retrieve_evidence", fake_retrieve)
    with TestClient(app) as client:
        client.llm = llm  # type: ignore[attr-defined]
        yield client
    get_settings.cache_clear()


def _assert_safe(response) -> None:
    assert "postgresql://" not in response.text
    assert "sk-test" not in response.text
    assert "Traceback" not in response.text


def test_ask_returns_grounded_answer(api_client: TestClient) -> None:
    collection = get_default_collection()
    response = api_client.post(
        f"/api/collections/{collection.id}/ask",
        json={"question": "How do refresh tokens expire?"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "answered"
    assert body["answer"] == "Refresh tokens expire after 3600 seconds."
    assert body["citations"][0]["filename"] == "guide.md"
    assert body["citations"][0]["chunk_id"]
    trace_text = str(body["trace"])
    assert "How do refresh tokens expire?" not in trace_text
    assert "Refresh tokens expire after 3600 seconds." not in trace_text
    _assert_safe(response)


def test_ask_rejects_empty_question(api_client: TestClient) -> None:
    collection = get_default_collection()
    response = api_client.post(
        f"/api/collections/{collection.id}/ask",
        json={"question": "   "},
    )
    assert response.status_code == 400
    _assert_safe(response)


def test_ask_unknown_collection_returns_404(api_client: TestClient) -> None:
    response = api_client.post(
        f"/api/collections/{uuid4()}/ask",
        json={"question": "How do refresh tokens expire?"},
    )
    assert response.status_code == 404
    _assert_safe(response)


def test_ask_missing_llm_config_returns_503(
    db_conn: psycopg.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    open_pool()
    monkeypatch.setenv("LLM_FAST_MODEL", "")
    monkeypatch.setenv("LLM_ANSWER_MODEL", "")
    monkeypatch.setenv("LLM_JUDGE_MODEL", "")
    from app.config import get_settings

    get_settings.cache_clear()
    collection = get_default_collection()
    with TestClient(app) as client:
        response = client.post(
            f"/api/collections/{collection.id}/ask",
            json={"question": "How do refresh tokens expire?"},
        )
    get_settings.cache_clear()
    assert response.status_code == 503
    assert "postgresql://" not in response.text


def test_ask_empty_retrieval_abstains_without_second_search(
    db_conn: psycopg.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    open_pool()
    monkeypatch.setenv("GEMINI_API_KEY", "sk-test")
    monkeypatch.setenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    monkeypatch.setenv("LLM_FAST_MODEL", "fast-model")
    monkeypatch.setenv("LLM_ANSWER_MODEL", "answer-model")
    monkeypatch.setenv("LLM_JUDGE_MODEL", "judge-model")
    from app.config import get_settings

    get_settings.cache_clear()
    llm = ScriptedLLM([analysis_ok()])
    calls = {"count": 0}

    def retrieve(collection_id: UUID, query: str, **kwargs: Any):
        calls["count"] += 1
        return []

    monkeypatch.setattr(
        "app.agent.service.LLMClient.from_settings",
        classmethod(lambda cls, *args, **kwargs: llm),
    )
    monkeypatch.setattr("app.retrieval.service.retrieve_evidence", retrieve)
    collection = get_default_collection()
    with TestClient(app) as client:
        response = client.post(
            f"/api/collections/{collection.id}/ask",
            json={"question": "How do refresh tokens expire?"},
        )
    get_settings.cache_clear()
    assert response.status_code == 200
    assert response.json()["status"] == "abstained"
    assert calls["count"] == 1
    assert response.json()["trace"]["retrieval_attempts"] == 1


def test_ask_stream_emits_steps_then_result(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json as _json

    from app.api import ask as ask_api

    collection = api_client.get("/api/collections/default").json()
    events = [
        {"type": "step", "node": "analyze"},
        {"type": "step", "node": "finalize"},
        {"type": "result", "result": {"status": "abstained"}},
    ]
    monkeypatch.setattr(ask_api, "prepare_ask", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(ask_api, "stream_ask", lambda _prepared: iter(events))

    response = api_client.post(
        f"/api/collections/{collection['id']}/ask/stream",
        json={"question": "anything"},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    frames = [
        _json.loads(line.removeprefix("data: "))
        for line in response.text.split("\n\n")
        if line.startswith("data: ")
    ]
    assert frames == events


def test_ask_stream_reports_errors_as_event(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json as _json

    from app.agent.errors import AskExecutionError
    from app.api import ask as ask_api

    collection = api_client.get("/api/collections/default").json()

    def failing(_prepared: object):
        yield {"type": "step", "node": "analyze"}
        raise AskExecutionError("boom")

    monkeypatch.setattr(ask_api, "prepare_ask", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(ask_api, "stream_ask", failing)

    response = api_client.post(
        f"/api/collections/{collection['id']}/ask/stream",
        json={"question": "anything"},
    )
    last = response.text.strip().split("\n\n")[-1].removeprefix("data: ")
    assert _json.loads(last) == {"type": "error", "detail": "Ask operation failed"}
