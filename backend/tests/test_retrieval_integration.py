from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import UUID

import psycopg
import pytest
from app.db import open_pool
from app.ingest.embeddings import EmbeddingsClient
from app.ingest.pipeline import ingest_upload
from app.ingest.registry import ACTIVE_INGESTIONS
from app.repositories import (
    ChunkInsert,
    NotFoundError,
    create_collection,
    create_document,
    delete_document,
    get_default_collection,
    insert_chunks,
)
from app.retrieval.errors import RetrievalQueryError
from app.retrieval.repository import query_has_lexemes, search_fts, search_vector
from app.retrieval.service import retrieve_evidence
from app.storage import FileStorage

pytestmark = pytest.mark.integration

DIMENSIONS = 1536
MODEL = "text-embedding-3-small"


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


def _axis_vector(axis: int, magnitude: float = 1.0) -> list[float]:
    values = [0.0] * DIMENSIONS
    values[axis] = magnitude
    return values


def _embeddings_for(vector: list[float]) -> EmbeddingsClient:
    def handler(kwargs: dict[str, Any]) -> SimpleNamespace:
        texts = kwargs["input"]
        return SimpleNamespace(
            data=[
                SimpleNamespace(index=index, embedding=list(vector))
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
    chunks: list[ChunkInsert],
    *,
    status: str = "ready",
) -> UUID:
    document = create_document(
        collection_id,
        filename,
        status=status,
        connection=connection,
    )
    insert_chunks(collection_id, document.id, chunks, connection=connection)
    return document.id


def test_query_has_lexemes_uses_simple_configuration(
    db_conn: psycopg.Connection,
) -> None:
    assert query_has_lexemes("auth tokens", connection=db_conn) is True
    assert query_has_lexemes("the", connection=db_conn) is True
    assert query_has_lexemes("!!!", connection=db_conn) is False


def test_fts_finds_lexical_matches_in_ready_documents(
    db_conn: psycopg.Connection,
) -> None:
    default = get_default_collection(connection=db_conn)
    _ready_document(
        db_conn,
        default.id,
        "auth.md",
        [
            ChunkInsert(
                ordinal=0,
                content="Refresh tokens expire after 3600 seconds.",
                embedding=_axis_vector(0),
            )
        ],
    )
    hits = search_fts(default.id, "tokens expire", limit=8, connection=db_conn)
    assert [hit.content for hit in hits] == [
        "Refresh tokens expire after 3600 seconds."
    ]
    assert hits[0].filename == "auth.md"
    assert hits[0].fts_score is not None


def test_vector_search_ranks_nearer_embeddings_first(
    db_conn: psycopg.Connection,
) -> None:
    default = get_default_collection(connection=db_conn)
    _ready_document(
        db_conn,
        default.id,
        "vectors.md",
        [
            ChunkInsert(
                ordinal=0,
                content="far lexical neighbor",
                embedding=_axis_vector(1),
            ),
            ChunkInsert(
                ordinal=1,
                content="near semantic neighbor",
                embedding=_axis_vector(0),
            ),
        ],
    )
    hits = search_vector(
        default.id,
        _axis_vector(0),
        limit=8,
        connection=db_conn,
    )
    assert [hit.ordinal for hit in hits] == [1, 0]
    assert hits[0].cosine_similarity is not None
    assert hits[1].cosine_similarity is not None
    assert hits[0].cosine_similarity > hits[1].cosine_similarity


def test_hybrid_fusion_prefers_chunks_found_by_both_channels(
    db_conn: psycopg.Connection,
) -> None:
    default = get_default_collection(connection=db_conn)
    _ready_document(
        db_conn,
        default.id,
        "hybrid.md",
        [
            ChunkInsert(
                ordinal=0,
                content="oauth tokens rotate nightly",
                embedding=_axis_vector(1),
            ),
            ChunkInsert(
                ordinal=1,
                content="unrelated gardening notes",
                embedding=_axis_vector(0, magnitude=0.5),
            ),
            ChunkInsert(
                ordinal=2,
                content="oauth tokens oauth tokens session cookies",
                embedding=_axis_vector(0),
            ),
        ],
    )
    results = retrieve_evidence(
        default.id,
        "oauth tokens",
        embeddings=_embeddings_for(_axis_vector(0)),
        connection=db_conn,
    )
    assert results
    assert results[0].content == "oauth tokens oauth tokens session cookies"
    assert results[0].fts_rank is not None
    assert results[0].vector_rank is not None
    assert {item.content for item in results} >= {
        "oauth tokens rotate nightly",
        "unrelated gardening notes",
        "oauth tokens oauth tokens session cookies",
    }


def test_retrieval_is_collection_isolated(
    db_conn: psycopg.Connection, unique_slug: str
) -> None:
    default = get_default_collection(connection=db_conn)
    other = create_collection(unique_slug, "Other", connection=db_conn)
    _ready_document(
        db_conn,
        default.id,
        "private.md",
        [
            ChunkInsert(
                ordinal=0,
                content="secret default collection token",
                embedding=_axis_vector(0),
            )
        ],
    )
    _ready_document(
        db_conn,
        other.id,
        "other.md",
        [
            ChunkInsert(
                ordinal=0,
                content="visible other collection token",
                embedding=_axis_vector(0),
            )
        ],
    )
    default_hits = retrieve_evidence(
        default.id,
        "collection token",
        embeddings=_embeddings_for(_axis_vector(0)),
        connection=db_conn,
    )
    other_hits = retrieve_evidence(
        other.id,
        "collection token",
        embeddings=_embeddings_for(_axis_vector(0)),
        connection=db_conn,
    )
    assert [hit.content for hit in default_hits] == ["secret default collection token"]
    assert [hit.content for hit in other_hits] == ["visible other collection token"]
    assert all(hit.collection_id == default.id for hit in default_hits)
    assert all(hit.collection_id == other.id for hit in other_hits)


def test_pending_and_failed_documents_are_excluded(
    db_conn: psycopg.Connection,
) -> None:
    default = get_default_collection(connection=db_conn)
    _ready_document(
        db_conn,
        default.id,
        "pending.md",
        [
            ChunkInsert(
                ordinal=0,
                content="pending billing webhook",
                embedding=_axis_vector(0),
            )
        ],
        status="pending",
    )
    _ready_document(
        db_conn,
        default.id,
        "failed.md",
        [
            ChunkInsert(
                ordinal=0,
                content="failed billing webhook",
                embedding=_axis_vector(0),
            )
        ],
        status="failed",
    )
    _ready_document(
        db_conn,
        default.id,
        "ready.md",
        [
            ChunkInsert(
                ordinal=0,
                content="ready billing webhook",
                embedding=_axis_vector(0),
            )
        ],
    )
    results = retrieve_evidence(
        default.id,
        "billing webhook",
        embeddings=_embeddings_for(_axis_vector(0)),
        connection=db_conn,
    )
    assert [hit.content for hit in results] == ["ready billing webhook"]


def test_ready_chunk_without_embedding_can_match_fts_only(
    db_conn: psycopg.Connection,
) -> None:
    default = get_default_collection(connection=db_conn)
    _ready_document(
        db_conn,
        default.id,
        "partial.md",
        [
            ChunkInsert(
                ordinal=0,
                content="null embedding invoice retry",
                embedding=None,
            ),
            ChunkInsert(
                ordinal=1,
                content="embedded payment capture",
                embedding=_axis_vector(0),
            ),
        ],
    )
    fts_hits = search_fts(default.id, "invoice retry", limit=8, connection=db_conn)
    vector_hits = search_vector(
        default.id, _axis_vector(0), limit=8, connection=db_conn
    )
    results = retrieve_evidence(
        default.id,
        "invoice retry",
        embeddings=_embeddings_for(_axis_vector(1)),
        connection=db_conn,
    )
    assert [hit.content for hit in fts_hits] == ["null embedding invoice retry"]
    assert [hit.content for hit in vector_hits] == ["embedded payment capture"]
    lexical = next(
        hit for hit in results if hit.content == "null embedding invoice retry"
    )
    assert lexical.fts_rank == 1
    assert lexical.vector_rank is None
    assert lexical.cosine_similarity is None


def test_evidence_includes_citation_metadata(db_conn: psycopg.Connection) -> None:
    default = get_default_collection(connection=db_conn)
    _ready_document(
        db_conn,
        default.id,
        "openapi.yaml",
        [
            ChunkInsert(
                ordinal=0,
                content="GET /pets lists pets",
                embedding=_axis_vector(0),
                heading_path="Pets",
                page_number=2,
                section_kind="openapi_operation",
                openapi_method="GET",
                openapi_path="/pets",
                openapi_operation_id="listPets",
            )
        ],
    )
    results = retrieve_evidence(
        default.id,
        "GET pets",
        embeddings=_embeddings_for(_axis_vector(0)),
        connection=db_conn,
    )
    assert len(results) == 1
    hit = results[0]
    assert hit.filename == "openapi.yaml"
    assert hit.heading_path == "Pets"
    assert hit.page_number == 2
    assert hit.section_kind == "openapi_operation"
    assert hit.openapi_method == "GET"
    assert hit.openapi_path == "/pets"
    assert hit.openapi_operation_id == "listPets"
    assert hit.document_id is not None
    assert hit.ordinal == 0


def test_deleted_documents_disappear_from_results(
    db_conn: psycopg.Connection,
) -> None:
    default = get_default_collection(connection=db_conn)
    document_id = _ready_document(
        db_conn,
        default.id,
        "gone.md",
        [
            ChunkInsert(
                ordinal=0,
                content="temporary retrieval passage",
                embedding=_axis_vector(0),
            )
        ],
    )
    before = retrieve_evidence(
        default.id,
        "retrieval passage",
        embeddings=_embeddings_for(_axis_vector(0)),
        connection=db_conn,
    )
    assert before
    delete_document(default.id, document_id, connection=db_conn)
    after = retrieve_evidence(
        default.id,
        "retrieval passage",
        embeddings=_embeddings_for(_axis_vector(0)),
        connection=db_conn,
    )
    assert after == []


def test_repeated_queries_are_deterministic(db_conn: psycopg.Connection) -> None:
    default = get_default_collection(connection=db_conn)
    _ready_document(
        db_conn,
        default.id,
        "stable.md",
        [
            ChunkInsert(
                ordinal=0,
                content="stable ranking token alpha",
                embedding=_axis_vector(0),
            ),
            ChunkInsert(
                ordinal=1,
                content="stable ranking token beta",
                embedding=_axis_vector(0),
            ),
        ],
    )
    first = retrieve_evidence(
        default.id,
        "ranking token",
        embeddings=_embeddings_for(_axis_vector(0)),
        connection=db_conn,
    )
    second = retrieve_evidence(
        default.id,
        "ranking token",
        embeddings=_embeddings_for(_axis_vector(0)),
        connection=db_conn,
    )
    assert [hit.chunk_id for hit in first] == [hit.chunk_id for hit in second]
    assert [hit.rrf_score for hit in first] == [hit.rrf_score for hit in second]


def test_m2_ingested_documents_are_searchable_without_reupload(
    db_conn: psycopg.Connection, tmp_path: Path
) -> None:
    open_pool()
    ACTIVE_INGESTIONS.clear()
    storage = FileStorage(tmp_path / "uploads")
    embeddings = _embeddings_for(_axis_vector(0))
    try:
        document = ingest_upload(
            "guide.md",
            b"# Auth\n\nTokens expire after 3600 seconds.\n",
            "text/markdown",
            storage=storage,
            embeddings=embeddings,
        )
    finally:
        ACTIVE_INGESTIONS.clear()

    results = retrieve_evidence(
        document.collection_id,
        "Tokens expire",
        embeddings=embeddings,
        connection=db_conn,
    )
    assert document.status == "ready"
    assert results
    assert results[0].document_id == document.id
    assert results[0].filename == "guide.md"
    assert "Tokens expire after 3600 seconds." in results[0].content


def test_retrieve_evidence_rejects_punctuation_only_query(
    db_conn: psycopg.Connection,
) -> None:
    default = get_default_collection(connection=db_conn)
    with pytest.raises(RetrievalQueryError, match="searchable"):
        retrieve_evidence(
            default.id,
            "!!!",
            embeddings=_embeddings_for(_axis_vector(0)),
            connection=db_conn,
        )


def test_retrieve_evidence_unknown_collection_is_not_found(
    db_conn: psycopg.Connection,
) -> None:
    missing = UUID("00000000-0000-0000-0000-000000000099")
    with pytest.raises(NotFoundError, match="Collection not found"):
        retrieve_evidence(
            missing,
            "auth tokens",
            embeddings=_embeddings_for(_axis_vector(0)),
            connection=db_conn,
        )


def test_empty_collection_returns_no_evidence(db_conn: psycopg.Connection) -> None:
    default = get_default_collection(connection=db_conn)
    results = retrieve_evidence(
        default.id,
        "auth tokens",
        embeddings=_embeddings_for(_axis_vector(0)),
        connection=db_conn,
    )
    assert results == []
