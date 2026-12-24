from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import pytest
from app.config import Settings
from app.ingest.embeddings import (
    EmbeddingConfigError,
    EmbeddingProviderError,
    EmbeddingsClient,
)
from app.repositories import NotFoundError
from app.retrieval.errors import RetrievalConfigError, RetrievalQueryError
from app.retrieval.repository import RetrievalCandidate
from app.retrieval.service import retrieve_evidence

DIMENSIONS = 1536
COLLECTION_ID = UUID("00000000-0000-0000-0000-000000000001")
CHUNK_A = UUID("00000000-0000-0000-0000-00000000000a")
CHUNK_B = UUID("00000000-0000-0000-0000-00000000000b")
DOCUMENT_ID = UUID("00000000-0000-0000-0000-0000000000d1")


class FakeEmbeddingsAPI:
    def __init__(self, handler: Callable[[dict[str, Any]], Any]) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self._handler(kwargs)


class FakeOpenAI:
    def __init__(self, handler: Callable[[dict[str, Any]], Any]) -> None:
        self.embeddings = FakeEmbeddingsAPI(handler)


def _vector(seed: float = 1.0) -> list[float]:
    return [seed + (offset * 0.0001) for offset in range(DIMENSIONS)]


def _success_handler(kwargs: dict[str, Any]) -> SimpleNamespace:
    texts = kwargs["input"]
    return SimpleNamespace(
        data=[
            SimpleNamespace(index=index, embedding=_vector(float(index + 1)))
            for index, _text in enumerate(texts)
        ]
    )


def _client(
    handler: Callable[[dict[str, Any]], Any] | None = None,
    **overrides: Any,
) -> tuple[EmbeddingsClient, FakeOpenAI]:
    fake = FakeOpenAI(handler if handler is not None else _success_handler)
    params = {
        "api_key": "sk-test",
        "model": "text-embedding-3-small",
        "timeout_seconds": 5.0,
        "max_retries": 0,
        "batch_size": 64,
        "dimensions": DIMENSIONS,
        "client": fake,
        "sleeper": lambda _delay: None,
    }
    params.update(overrides)
    return EmbeddingsClient(**params), fake


def _settings(monkeypatch: pytest.MonkeyPatch, **overrides: Any) -> Settings:
    monkeypatch.setenv(
        "DATABASE_URL",
        "postgresql://documind:documind@127.0.0.1:5432/documind",
    )
    settings = Settings(_env_file=None)
    if overrides:
        return settings.model_copy(update=overrides)
    return settings


def _candidate(
    chunk_id: UUID,
    *,
    content: str = "passage",
    fts_score: float | None = None,
    cosine_similarity: float | None = None,
) -> RetrievalCandidate:
    return RetrievalCandidate(
        chunk_id=chunk_id,
        collection_id=COLLECTION_ID,
        document_id=DOCUMENT_ID,
        ordinal=0,
        content=content,
        filename="guide.md",
        heading_path="Auth",
        page_number=1,
        section_kind="body",
        openapi_method=None,
        openapi_path=None,
        openapi_operation_id=None,
        fts_score=fts_score,
        cosine_similarity=cosine_similarity,
    )


@pytest.fixture
def retrieval_stubs(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {
        "lexemes": True,
        "fts": [],
        "vector": [],
        "collection_error": None,
    }

    def fake_get_collection(collection_id: UUID, connection: object = None) -> object:
        if state["collection_error"] is not None:
            raise state["collection_error"]
        return SimpleNamespace(id=collection_id)

    monkeypatch.setattr("app.retrieval.service.get_collection", fake_get_collection)
    monkeypatch.setattr(
        "app.retrieval.service.query_has_lexemes",
        lambda _query, connection=None: state["lexemes"],
    )
    monkeypatch.setattr(
        "app.retrieval.service.search_fts",
        lambda *_args, **_kwargs: list(state["fts"]),
    )
    monkeypatch.setattr(
        "app.retrieval.service.search_vector",
        lambda *_args, **_kwargs: list(state["vector"]),
    )
    return state


def test_retrieve_evidence_rejects_empty_and_whitespace_queries(
    monkeypatch: pytest.MonkeyPatch, retrieval_stubs: dict[str, Any]
) -> None:
    client, fake = _client()
    settings = _settings(monkeypatch)
    for query in ("", "   ", "\n\t"):
        with pytest.raises(RetrievalQueryError, match="empty"):
            retrieve_evidence(
                COLLECTION_ID,
                query,
                settings=settings,
                embeddings=client,
            )
    assert fake.embeddings.calls == []
    assert retrieval_stubs["fts"] == []


def test_retrieve_evidence_rejects_overlong_query(
    monkeypatch: pytest.MonkeyPatch, retrieval_stubs: dict[str, Any]
) -> None:
    client, fake = _client()
    settings = _settings(monkeypatch, retrieval_max_query_characters=8)
    with pytest.raises(RetrievalQueryError, match="maximum length"):
        retrieve_evidence(
            COLLECTION_ID,
            "too long query",
            settings=settings,
            embeddings=client,
        )
    assert fake.embeddings.calls == []


def test_retrieve_evidence_rejects_empty_tsquery_before_embedding(
    monkeypatch: pytest.MonkeyPatch, retrieval_stubs: dict[str, Any]
) -> None:
    retrieval_stubs["lexemes"] = False
    client, fake = _client()
    with pytest.raises(RetrievalQueryError, match="searchable"):
        retrieve_evidence(
            COLLECTION_ID,
            "!!!",
            settings=_settings(monkeypatch),
            embeddings=client,
        )
    assert fake.embeddings.calls == []


def test_retrieve_evidence_raises_when_collection_is_missing(
    monkeypatch: pytest.MonkeyPatch, retrieval_stubs: dict[str, Any]
) -> None:
    retrieval_stubs["collection_error"] = NotFoundError("Collection not found")
    client, fake = _client()
    with pytest.raises(NotFoundError, match="Collection not found"):
        retrieve_evidence(
            COLLECTION_ID,
            "auth tokens",
            settings=_settings(monkeypatch),
            embeddings=client,
        )
    assert fake.embeddings.calls == []


def test_retrieve_evidence_rejects_non_schema_dimensions(
    monkeypatch: pytest.MonkeyPatch, retrieval_stubs: dict[str, Any]
) -> None:
    client, fake = _client()
    with pytest.raises(RetrievalConfigError, match="1536"):
        retrieve_evidence(
            COLLECTION_ID,
            "auth tokens",
            settings=_settings(monkeypatch, embedding_dimensions=4),
            embeddings=client,
        )
    assert fake.embeddings.calls == []


def test_retrieve_evidence_fails_closed_on_missing_embedding_config(
    monkeypatch: pytest.MonkeyPatch, retrieval_stubs: dict[str, Any]
) -> None:
    retrieval_stubs["fts"] = [_candidate(CHUNK_A, fts_score=0.9)]
    client, fake = _client(api_key="")
    with pytest.raises(EmbeddingConfigError, match="OPENAI_API_KEY"):
        retrieve_evidence(
            COLLECTION_ID,
            "auth tokens",
            settings=_settings(monkeypatch),
            embeddings=client,
        )
    assert fake.embeddings.calls == []


def test_retrieve_evidence_fails_closed_on_provider_error(
    monkeypatch: pytest.MonkeyPatch, retrieval_stubs: dict[str, Any]
) -> None:
    retrieval_stubs["fts"] = [_candidate(CHUNK_A, fts_score=0.9)]

    def handler(_kwargs: dict[str, Any]) -> SimpleNamespace:
        raise RuntimeError("provider down")

    client, _fake = _client(handler)
    with pytest.raises(EmbeddingProviderError, match="Embedding provider"):
        retrieve_evidence(
            COLLECTION_ID,
            "auth tokens",
            settings=_settings(monkeypatch),
            embeddings=client,
        )


def test_retrieve_evidence_fuses_and_deduplicates_candidates(
    monkeypatch: pytest.MonkeyPatch, retrieval_stubs: dict[str, Any]
) -> None:
    retrieval_stubs["fts"] = [
        _candidate(CHUNK_A, content="lexical", fts_score=0.8),
        _candidate(CHUNK_B, content="both", fts_score=0.4),
    ]
    retrieval_stubs["vector"] = [
        _candidate(CHUNK_B, content="both", cosine_similarity=0.99),
    ]
    client, fake = _client()
    results = retrieve_evidence(
        COLLECTION_ID,
        "  auth tokens  ",
        settings=_settings(monkeypatch),
        embeddings=client,
    )
    assert [item.chunk_id for item in results] == [CHUNK_B, CHUNK_A]
    assert results[0].fts_rank == 2
    assert results[0].vector_rank == 1
    assert results[0].filename == "guide.md"
    assert results[0].heading_path == "Auth"
    assert results[1].vector_rank is None
    assert fake.embeddings.calls[0]["input"] == ["auth tokens"]


def test_retrieve_evidence_returns_empty_list_when_nothing_matches(
    monkeypatch: pytest.MonkeyPatch, retrieval_stubs: dict[str, Any]
) -> None:
    client, _fake = _client()
    results = retrieve_evidence(
        COLLECTION_ID,
        "auth tokens",
        settings=_settings(monkeypatch),
        embeddings=client,
    )
    assert results == []


def test_retrieve_evidence_rejects_non_string_query(
    monkeypatch: pytest.MonkeyPatch, retrieval_stubs: dict[str, Any]
) -> None:
    client, fake = _client()
    with pytest.raises(RetrievalQueryError, match="string"):
        retrieve_evidence(
            COLLECTION_ID,
            uuid4(),  # type: ignore[arg-type]
            settings=_settings(monkeypatch),
            embeddings=client,
        )
    assert fake.embeddings.calls == []
