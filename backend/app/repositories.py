"""SQL repositories for collections, documents, and chunks."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID

import psycopg
from psycopg.errors import ForeignKeyViolation, RaiseException, UniqueViolation
from psycopg.rows import dict_row

from app.db import pooled_connection, transaction


class _UnsetType:
    """Sentinel for omitted update_document() arguments."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "UNSET"


UNSET = _UnsetType()

DOCUMENT_COLUMNS = """
    id,
    collection_id,
    filename,
    content_type,
    byte_size,
    checksum_sha256,
    storage_path,
    status,
    error_message,
    extracted_text,
    ingestion_heartbeat_at,
    created_at,
    updated_at
"""

CHUNK_COLUMNS = """
    id,
    collection_id,
    document_id,
    ordinal,
    content,
    embedding,
    heading_path,
    page_number,
    section_kind,
    openapi_method,
    openapi_path,
    openapi_operation_id,
    created_at,
    updated_at
"""


class PersistenceError(Exception):
    """Base error for persistence failures."""


class NotFoundError(PersistenceError):
    """Raised when a scoped row does not exist."""


class ConflictError(PersistenceError):
    """Raised when a uniqueness or foreign-key constraint fails."""


class DefaultCollectionError(PersistenceError):
    """Raised when the default collection seed is missing or protected."""


@dataclass(frozen=True)
class Collection:
    id: UUID
    slug: str
    name: str
    is_default: bool
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True)
class Document:
    id: UUID
    collection_id: UUID
    filename: str
    content_type: str | None
    byte_size: int | None
    checksum_sha256: str | None
    storage_path: str | None
    status: str
    error_message: str | None
    extracted_text: str | None
    ingestion_heartbeat_at: datetime | None
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True)
class Chunk:
    id: UUID
    collection_id: UUID
    document_id: UUID
    ordinal: int
    content: str
    embedding: str | None
    heading_path: str | None
    page_number: int | None
    section_kind: str | None
    openapi_method: str | None
    openapi_path: str | None
    openapi_operation_id: str | None
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True)
class ChunkInsert:
    ordinal: int
    content: str
    embedding: Sequence[float] | None = None
    heading_path: str | None = None
    page_number: int | None = None
    section_kind: str | None = None
    openapi_method: str | None = None
    openapi_path: str | None = None
    openapi_operation_id: str | None = None


def _collection_from_row(row: dict[str, Any]) -> Collection:
    return Collection(
        id=row["id"],
        slug=row["slug"],
        name=row["name"],
        is_default=row["is_default"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _document_from_row(row: dict[str, Any]) -> Document:
    return Document(
        id=row["id"],
        collection_id=row["collection_id"],
        filename=row["filename"],
        content_type=row["content_type"],
        byte_size=row["byte_size"],
        checksum_sha256=row["checksum_sha256"],
        storage_path=row["storage_path"],
        status=row["status"],
        error_message=row["error_message"],
        extracted_text=row["extracted_text"],
        ingestion_heartbeat_at=row["ingestion_heartbeat_at"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _chunk_from_row(row: dict[str, Any]) -> Chunk:
    embedding = row["embedding"]
    return Chunk(
        id=row["id"],
        collection_id=row["collection_id"],
        document_id=row["document_id"],
        ordinal=row["ordinal"],
        content=row["content"],
        embedding=None if embedding is None else str(embedding),
        heading_path=row["heading_path"],
        page_number=row["page_number"],
        section_kind=row["section_kind"],
        openapi_method=row["openapi_method"],
        openapi_path=row["openapi_path"],
        openapi_operation_id=row["openapi_operation_id"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _vector_literal(values: Sequence[float]) -> str:
    return "[" + ",".join(str(value) for value in values) + "]"


@contextmanager
def _write_connection(
    connection: psycopg.Connection | None,
) -> Iterator[psycopg.Connection]:
    if connection is not None:
        yield connection
        return
    with transaction() as owned:
        yield owned


@contextmanager
def _read_connection(
    connection: psycopg.Connection | None,
) -> Iterator[psycopg.Connection]:
    if connection is not None:
        yield connection
        return
    with pooled_connection() as owned:
        yield owned


def _raise_mapped(exc: Exception) -> None:
    if isinstance(exc, UniqueViolation | ForeignKeyViolation):
        raise ConflictError("Database constraint violated") from exc
    if isinstance(exc, RaiseException) and "default collection" in str(exc):
        raise DefaultCollectionError(str(exc).split("\n", 1)[0]) from exc
    raise exc


def get_default_collection(
    connection: psycopg.Connection | None = None,
) -> Collection:
    with _read_connection(connection) as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                """
                SELECT id, slug, name, is_default, created_at, updated_at
                FROM collections
                WHERE is_default = true
                """
            )
            row = cursor.fetchone()
    if row is None:
        raise DefaultCollectionError("Default collection is missing")
    return _collection_from_row(row)


def get_collection(
    collection_id: UUID,
    connection: psycopg.Connection | None = None,
) -> Collection:
    with _read_connection(connection) as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                """
                SELECT id, slug, name, is_default, created_at, updated_at
                FROM collections
                WHERE id = %s
                """,
                (collection_id,),
            )
            row = cursor.fetchone()
    if row is None:
        raise NotFoundError("Collection not found")
    return _collection_from_row(row)


def create_collection(
    slug: str,
    name: str,
    connection: psycopg.Connection | None = None,
) -> Collection:
    try:
        with _write_connection(connection) as conn:
            with conn.cursor(row_factory=dict_row) as cursor:
                cursor.execute(
                    """
                    INSERT INTO collections (slug, name, is_default)
                    VALUES (%s, %s, false)
                    RETURNING id, slug, name, is_default, created_at, updated_at
                    """,
                    (slug, name),
                )
                row = cursor.fetchone()
    except Exception as exc:
        _raise_mapped(exc)
        raise
    assert row is not None
    return _collection_from_row(row)


def create_document(
    collection_id: UUID,
    filename: str,
    *,
    content_type: str | None = None,
    byte_size: int | None = None,
    checksum_sha256: str | None = None,
    storage_path: str | None = None,
    status: str = "pending",
    error_message: str | None = None,
    extracted_text: str | None = None,
    ingestion_heartbeat_at: datetime | None = None,
    connection: psycopg.Connection | None = None,
) -> Document:
    try:
        with _write_connection(connection) as conn:
            with conn.cursor(row_factory=dict_row) as cursor:
                cursor.execute(
                    f"""
                    INSERT INTO documents (
                        collection_id,
                        filename,
                        content_type,
                        byte_size,
                        checksum_sha256,
                        storage_path,
                        status,
                        error_message,
                        extracted_text,
                        ingestion_heartbeat_at
                    )
                    VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s,
                        CASE
                            WHEN %s::timestamptz IS NOT NULL THEN %s::timestamptz
                            WHEN %s = 'pending' THEN now()
                            ELSE NULL
                        END
                    )
                    RETURNING {DOCUMENT_COLUMNS}
                    """,
                    (
                        collection_id,
                        filename,
                        content_type,
                        byte_size,
                        checksum_sha256,
                        storage_path,
                        status,
                        error_message,
                        extracted_text,
                        ingestion_heartbeat_at,
                        ingestion_heartbeat_at,
                        status,
                    ),
                )
                row = cursor.fetchone()
    except Exception as exc:
        _raise_mapped(exc)
        raise
    assert row is not None
    return _document_from_row(row)


def get_document(
    collection_id: UUID,
    document_id: UUID,
    connection: psycopg.Connection | None = None,
) -> Document:
    with _read_connection(connection) as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                f"""
                SELECT {DOCUMENT_COLUMNS}
                FROM documents
                WHERE collection_id = %s AND id = %s
                """,
                (collection_id, document_id),
            )
            row = cursor.fetchone()
    if row is None:
        raise NotFoundError("Document not found")
    return _document_from_row(row)


def get_document_by_checksum(
    collection_id: UUID,
    checksum_sha256: str,
    connection: psycopg.Connection | None = None,
) -> Document | None:
    """Return the pending or ready document for this collection checksum.

    Failed documents are ignored so a retry upload can proceed. The partial
    unique index remains the final duplicate authority.
    """
    with _read_connection(connection) as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                f"""
                SELECT {DOCUMENT_COLUMNS}
                FROM documents
                WHERE collection_id = %s
                  AND checksum_sha256 = %s
                  AND status IN ('pending', 'ready')
                """,
                (collection_id, checksum_sha256),
            )
            row = cursor.fetchone()
    if row is None:
        return None
    return _document_from_row(row)


def list_documents(
    collection_id: UUID,
    connection: psycopg.Connection | None = None,
) -> list[Document]:
    with _read_connection(connection) as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                f"""
                SELECT {DOCUMENT_COLUMNS}
                FROM documents
                WHERE collection_id = %s
                ORDER BY created_at, id
                """,
                (collection_id,),
            )
            rows = cursor.fetchall()
    return [_document_from_row(row) for row in rows]


def list_pending_documents(
    connection: psycopg.Connection | None = None,
) -> list[Document]:
    """Return pending documents across collections for startup recovery.

    Each row still includes collection_id so later recovery writes remain
    collection-scoped.
    """
    with _read_connection(connection) as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                f"""
                SELECT {DOCUMENT_COLUMNS}
                FROM documents
                WHERE status = 'pending'
                ORDER BY created_at, id
                """
            )
            rows = cursor.fetchall()
    return [_document_from_row(row) for row in rows]


def update_document(
    collection_id: UUID,
    document_id: UUID,
    *,
    filename: str | _UnsetType = UNSET,
    content_type: str | None | _UnsetType = UNSET,
    byte_size: int | None | _UnsetType = UNSET,
    checksum_sha256: str | None | _UnsetType = UNSET,
    storage_path: str | None | _UnsetType = UNSET,
    status: str | _UnsetType = UNSET,
    error_message: str | None | _UnsetType = UNSET,
    extracted_text: str | None | _UnsetType = UNSET,
    ingestion_heartbeat_at: datetime | None | _UnsetType = UNSET,
    clear_error_message: bool = False,
    connection: psycopg.Connection | None = None,
) -> Document:
    assignments: list[str] = []
    values: list[Any] = []
    if clear_error_message:
        error_message = None
    provided = {
        "filename": filename,
        "content_type": content_type,
        "byte_size": byte_size,
        "checksum_sha256": checksum_sha256,
        "storage_path": storage_path,
        "status": status,
        "error_message": error_message,
        "extracted_text": extracted_text,
        "ingestion_heartbeat_at": ingestion_heartbeat_at,
    }
    for column, value in provided.items():
        if value is UNSET:
            continue
        assignments.append(f"{column} = %s")
        values.append(value)
    if not assignments:
        return get_document(collection_id, document_id, connection=connection)

    try:
        with _write_connection(connection) as conn:
            with conn.cursor(row_factory=dict_row) as cursor:
                cursor.execute(
                    f"""
                    UPDATE documents
                    SET {", ".join(assignments)}
                    WHERE collection_id = %s AND id = %s
                    RETURNING {DOCUMENT_COLUMNS}
                    """,
                    (*values, collection_id, document_id),
                )
                row = cursor.fetchone()
    except Exception as exc:
        _raise_mapped(exc)
        raise
    if row is None:
        raise NotFoundError("Document not found")
    return _document_from_row(row)


def touch_ingestion_heartbeat(
    collection_id: UUID,
    document_id: UUID,
    connection: psycopg.Connection | None = None,
) -> Document:
    try:
        with _write_connection(connection) as conn:
            with conn.cursor(row_factory=dict_row) as cursor:
                cursor.execute(
                    f"""
                    UPDATE documents
                    SET ingestion_heartbeat_at = now()
                    WHERE collection_id = %s AND id = %s
                    RETURNING {DOCUMENT_COLUMNS}
                    """,
                    (collection_id, document_id),
                )
                row = cursor.fetchone()
    except Exception as exc:
        _raise_mapped(exc)
        raise
    if row is None:
        raise NotFoundError("Document not found")
    return _document_from_row(row)


def insert_chunks(
    collection_id: UUID,
    document_id: UUID,
    chunks: Sequence[ChunkInsert],
    connection: psycopg.Connection | None = None,
) -> list[Chunk]:
    get_document(collection_id, document_id, connection=connection)
    inserted: list[Chunk] = []
    try:
        with _write_connection(connection) as conn:
            with conn.cursor(row_factory=dict_row) as cursor:
                for chunk in chunks:
                    embedding = (
                        None
                        if chunk.embedding is None
                        else _vector_literal(chunk.embedding)
                    )
                    cursor.execute(
                        f"""
                        INSERT INTO chunks (
                            collection_id,
                            document_id,
                            ordinal,
                            content,
                            embedding,
                            heading_path,
                            page_number,
                            section_kind,
                            openapi_method,
                            openapi_path,
                            openapi_operation_id
                        )
                        VALUES (
                            %s, %s, %s, %s, %s::vector, %s, %s, %s, %s, %s, %s
                        )
                        RETURNING {CHUNK_COLUMNS}
                        """,
                        (
                            collection_id,
                            document_id,
                            chunk.ordinal,
                            chunk.content,
                            embedding,
                            chunk.heading_path,
                            chunk.page_number,
                            chunk.section_kind,
                            chunk.openapi_method,
                            chunk.openapi_path,
                            chunk.openapi_operation_id,
                        ),
                    )
                    row = cursor.fetchone()
                    assert row is not None
                    inserted.append(_chunk_from_row(row))
    except Exception as exc:
        _raise_mapped(exc)
        raise
    return inserted


def list_chunks(
    collection_id: UUID,
    document_id: UUID,
    connection: psycopg.Connection | None = None,
) -> list[Chunk]:
    get_document(collection_id, document_id, connection=connection)
    with _read_connection(connection) as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                f"""
                SELECT {CHUNK_COLUMNS}
                FROM chunks
                WHERE collection_id = %s AND document_id = %s
                ORDER BY ordinal, id
                """,
                (collection_id, document_id),
            )
            rows = cursor.fetchall()
    return [_chunk_from_row(row) for row in rows]


def delete_chunks(
    collection_id: UUID,
    document_id: UUID,
    connection: psycopg.Connection | None = None,
) -> int:
    get_document(collection_id, document_id, connection=connection)
    try:
        with _write_connection(connection) as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    DELETE FROM chunks
                    WHERE collection_id = %s AND document_id = %s
                    """,
                    (collection_id, document_id),
                )
                deleted = cursor.rowcount
    except Exception as exc:
        _raise_mapped(exc)
        raise
    return deleted


def delete_document(
    collection_id: UUID,
    document_id: UUID,
    connection: psycopg.Connection | None = None,
) -> None:
    try:
        with _write_connection(connection) as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    DELETE FROM documents
                    WHERE collection_id = %s AND id = %s
                    """,
                    (collection_id, document_id),
                )
                deleted = cursor.rowcount
    except Exception as exc:
        _raise_mapped(exc)
        raise
    if deleted == 0:
        raise NotFoundError("Document not found")
