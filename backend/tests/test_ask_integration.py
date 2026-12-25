from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any
from uuid import UUID

import psycopg
import pytest
from app.agent.service import ask_collection
from app.db import open_pool
from app.ingest.embeddings import EmbeddingsClient
from app.main import app
from app.repositories import (
    ChunkInsert,
    create_collection,
    create_document,
    get_default_collection,
    insert_chunks,
)
from fastapi.testclient import TestClient

from tests.helpers_ask import (
    ScriptedLLM,
    analysis_ok,
    draft_answered,
    grade_sufficient,
    make_settings,
    verify_pass,
)

pytestmark = pytest.mark.integration

DIMENSIONS = 1536
MODEL = "text-embedding-3-small"


class FakeEmbeddingsAPI:
    def __init__(self, handler: Callable[[dict[str, Any]], Any]) -> None:
        self._handler = handler

    def create(self, **kwargs: Any) -> Any:
        return self._handler(kwargs)


class FakeOpenAI:
    def __init__(self, handler: Callable[[dict[str, Any]], Any]) -> None:
        self.embeddings = FakeEmbeddingsAPI(handler)


def _axis_vector(axis: int) -> list[float]:
    values = [0.0] * DIMENSIONS
    values[axis] = 1.0
    return values


def _embeddings() -> EmbeddingsClient:
    def handler(kwargs: dict[str, Any]) -> SimpleNamespace:
        texts = kwargs["input"]
        return SimpleNamespace(
            data=[
                SimpleNamespace(index=index, embedding=_axis_vector(0))
                for index, _text in enumerate(texts)
            ]
        )

    return EmbeddingsClient(
        api_key="sk-test",
        model=MODEL,
        timeout_seconds=5.0,
        max_retries=0,
        batch_size=64,
        dimensions=DIMENSIONS,
        client=FakeOpenAI(handler),
        sleeper=lambda _delay: None,
    )


def _ready_document(
    connection: psycopg.Connection,
    collection_id: UUID,
    filename: str,
    content: str,
    *,
    page_number: int = 2,
) -> UUID:
    document = create_document(
        collection_id,
        filename,
        status="ready",
        connection=connection,
    )
    insert_chunks(
        collection_id,
        document.id,
        [
            ChunkInsert(
                ordinal=0,
                content=content,
                embedding=_axis_vector(0),
                heading_path="Auth",
                page_number=page_number,
                section_kind="body",
            )
        ],
        connection=connection,
    )
    return document.id


def _chunk_row(connection: psycopg.Connection, collection_id: UUID) -> dict[str, Any]:
    row = connection.execute(
        """
        SELECT c.id, d.filename, c.page_number, c.content
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        WHERE c.collection_id = %s
        ORDER BY c.ordinal
        """,
        (collection_id,),
    ).fetchone()
    assert row is not None
    return {
        "chunk_id": row[0],
        "filename": row[1],
        "page_number": row[2],
        "content": row[3],
    }


def test_ask_cites_retrieved_m3_chunk_metadata(
    db_conn: psycopg.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    default = get_default_collection(connection=db_conn)
    _ready_document(
        db_conn,
        default.id,
        "auth.md",
        "Refresh tokens expire after 3600 seconds.",
        page_number=4,
    )
    stored = _chunk_row(db_conn, default.id)
    llm = ScriptedLLM(
        [analysis_ok(), grade_sufficient(), draft_answered(), verify_pass()]
    )
    result = ask_collection(
        default.id,
        "How do refresh tokens expire?",
        settings=make_settings(monkeypatch),
        llm=llm,  # type: ignore[arg-type]
        embeddings=_embeddings(),
        connection=db_conn,
    )
    assert result.status == "answered"
    assert result.citations[0].chunk_id == stored["chunk_id"]
    assert result.citations[0].filename == "auth.md"
    assert result.citations[0].page_number == 4
    assert "3600" in (result.citations[0].excerpt or "")


def test_ask_collection_isolation_never_cites_other_collection(
    db_conn: psycopg.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    default = get_default_collection(connection=db_conn)
    other = create_collection("other-ask", "Other", connection=db_conn)
    _ready_document(
        db_conn,
        default.id,
        "collection-a.md",
        "Refresh tokens expire after 3600 seconds.",
    )
    _ready_document(
        db_conn,
        other.id,
        "collection-b.md",
        "Refresh tokens expire after 99 seconds.",
        page_number=9,
    )
    stored_a = _chunk_row(db_conn, default.id)
    llm = ScriptedLLM(
        [analysis_ok(), grade_sufficient(), draft_answered(), verify_pass()]
    )
    result = ask_collection(
        default.id,
        "How do refresh tokens expire?",
        settings=make_settings(monkeypatch),
        llm=llm,  # type: ignore[arg-type]
        embeddings=_embeddings(),
        connection=db_conn,
    )
    assert result.status == "answered"
    assert {citation.filename for citation in result.citations} == {"collection-a.md"}
    assert result.citations[0].chunk_id == stored_a["chunk_id"]
    assert all(citation.filename != "collection-b.md" for citation in result.citations)


def test_ask_empty_collection_abstains_after_one_real_retrieval(
    db_conn: psycopg.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    default = get_default_collection(connection=db_conn)
    llm = ScriptedLLM([analysis_ok()])
    result = ask_collection(
        default.id,
        "How do refresh tokens expire?",
        settings=make_settings(monkeypatch),
        llm=llm,  # type: ignore[arg-type]
        embeddings=_embeddings(),
        connection=db_conn,
    )
    assert result.status == "abstained"
    assert result.trace.retrieval_attempts == 1
    assert len(llm.calls) == 1
    grade_events = [event for event in result.trace.events if event.node == "grade"]
    assert grade_events[0].status == "skipped"


def test_ask_http_end_to_end_with_ingested_chunks(
    db_conn: psycopg.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    open_pool()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("EMBEDDING_MODEL", "text-embedding-3-small")
    monkeypatch.setenv("LLM_FAST_MODEL", "fast-model")
    monkeypatch.setenv("LLM_ANSWER_MODEL", "answer-model")
    monkeypatch.setenv("LLM_JUDGE_MODEL", "judge-model")
    from app.config import get_settings

    get_settings.cache_clear()
    default = get_default_collection(connection=db_conn)
    _ready_document(
        db_conn,
        default.id,
        "guide.md",
        "Refresh tokens expire after 3600 seconds.",
        page_number=2,
    )
    stored = _chunk_row(db_conn, default.id)
    llm = ScriptedLLM(
        [analysis_ok(), grade_sufficient(), draft_answered(), verify_pass()]
    )
    monkeypatch.setattr(
        "app.agent.service.LLMClient.from_settings",
        classmethod(lambda cls, *args, **kwargs: llm),
    )
    monkeypatch.setattr(
        "app.retrieval.service.EmbeddingsClient.from_settings",
        classmethod(lambda cls, *args, **kwargs: _embeddings()),
    )
    with TestClient(app) as client:
        response = client.post(
            f"/api/collections/{default.id}/ask",
            json={"question": "How do refresh tokens expire?"},
        )
    get_settings.cache_clear()
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "answered"
    assert body["citations"][0]["chunk_id"] == str(stored["chunk_id"])
    assert body["citations"][0]["filename"] == "guide.md"
    assert body["citations"][0]["page_number"] == 2
    assert "postgresql://" not in response.text
    assert "sk-test" not in response.text
