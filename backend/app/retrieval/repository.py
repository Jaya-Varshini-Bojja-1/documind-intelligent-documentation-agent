"""Collection-scoped PostgreSQL FTS and exact cosine retrieval queries."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import psycopg
from psycopg.rows import dict_row

from app.db import pooled_connection

REQUIRED_EMBEDDING_DIMENSIONS = 1536

_CANDIDATE_COLUMNS = """
    chunks.id AS chunk_id,
    chunks.collection_id,
    chunks.document_id,
    chunks.ordinal,
    chunks.content,
    documents.filename,
    chunks.heading_path,
    chunks.page_number,
    chunks.section_kind,
    chunks.openapi_method,
    chunks.openapi_path,
    chunks.openapi_operation_id
"""


@dataclass(frozen=True)
class RetrievalCandidate:
    chunk_id: UUID
    collection_id: UUID
    document_id: UUID
    ordinal: int
    content: str
    filename: str
    heading_path: str | None
    page_number: int | None
    section_kind: str | None
    openapi_method: str | None
    openapi_path: str | None
    openapi_operation_id: str | None
    fts_score: float | None = None
    cosine_similarity: float | None = None


@contextmanager
def _read_connection(
    connection: psycopg.Connection | None,
) -> Iterator[psycopg.Connection]:
    if connection is not None:
        yield connection
        return
    with pooled_connection() as owned:
        yield owned


def _vector_literal(values: Sequence[float]) -> str:
    return "[" + ",".join(str(value) for value in values) + "]"


def _candidate_from_row(row: dict[str, Any]) -> RetrievalCandidate:
    fts_score = row.get("fts_score")
    cosine_similarity = row.get("cosine_similarity")
    return RetrievalCandidate(
        chunk_id=row["chunk_id"],
        collection_id=row["collection_id"],
        document_id=row["document_id"],
        ordinal=row["ordinal"],
        content=row["content"],
        filename=row["filename"],
        heading_path=row["heading_path"],
        page_number=row["page_number"],
        section_kind=row["section_kind"],
        openapi_method=row["openapi_method"],
        openapi_path=row["openapi_path"],
        openapi_operation_id=row["openapi_operation_id"],
        fts_score=None if fts_score is None else float(fts_score),
        cosine_similarity=(
            None if cosine_similarity is None else float(cosine_similarity)
        ),
    )


def query_has_lexemes(
    query: str,
    connection: psycopg.Connection | None = None,
) -> bool:
    """Return whether the simple-config query contains searchable lexemes."""
    with _read_connection(connection) as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                "SELECT numnode(plainto_tsquery('simple', %s)) > 0",
                (query,),
            )
            row = cursor.fetchone()
    return bool(row and row[0])


def search_fts(
    collection_id: UUID,
    query: str,
    *,
    limit: int,
    connection: psycopg.Connection | None = None,
) -> list[RetrievalCandidate]:
    """Return ready, collection-scoped full-text candidates."""
    with _read_connection(connection) as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                f"""
                SELECT
                    {_CANDIDATE_COLUMNS},
                    ts_rank(
                        chunks.search_vector,
                        plainto_tsquery('simple', %s)
                    ) AS fts_score
                FROM chunks
                INNER JOIN documents
                    ON documents.id = chunks.document_id
                   AND documents.collection_id = chunks.collection_id
                WHERE chunks.collection_id = %s
                  AND documents.collection_id = %s
                  AND documents.status = 'ready'
                  AND chunks.search_vector @@ plainto_tsquery('simple', %s)
                ORDER BY fts_score DESC, chunks.id ASC
                LIMIT %s
                """,
                (query, collection_id, collection_id, query, limit),
            )
            rows = cursor.fetchall()
    return [_candidate_from_row(row) for row in rows]


def search_vector(
    collection_id: UUID,
    embedding: Sequence[float],
    *,
    limit: int,
    connection: psycopg.Connection | None = None,
) -> list[RetrievalCandidate]:
    """Return ready, collection-scoped exact cosine candidates."""
    if len(embedding) != REQUIRED_EMBEDDING_DIMENSIONS:
        raise ValueError("Query embedding must have 1536 dimensions")
    vector = _vector_literal(embedding)
    with _read_connection(connection) as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                f"""
                SELECT
                    {_CANDIDATE_COLUMNS},
                    1 - (chunks.embedding <=> %s::vector) AS cosine_similarity
                FROM chunks
                INNER JOIN documents
                    ON documents.id = chunks.document_id
                   AND documents.collection_id = chunks.collection_id
                WHERE chunks.collection_id = %s
                  AND documents.collection_id = %s
                  AND documents.status = 'ready'
                  AND chunks.embedding IS NOT NULL
                ORDER BY chunks.embedding <=> %s::vector, chunks.id ASC
                LIMIT %s
                """,
                (vector, collection_id, collection_id, vector, limit),
            )
            rows = cursor.fetchall()
    return [_candidate_from_row(row) for row in rows]
