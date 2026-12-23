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
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True)
class ChunkInsert:
    ordinal: int
    content: str
    embedding: Sequence[float] | None = None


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
    connection: psycopg.Connection | None = None,
) -> Document:
    try:
        with _write_connection(connection) as conn:
            with conn.cursor(row_factory=dict_row) as cursor:
                cursor.execute(
                    """
                    INSERT INTO documents (
                        collection_id,
                        filename,
                        content_type,
                        byte_size,
                        checksum_sha256,
                        storage_path,
                        status,
                        error_message
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING
                        id,
                        collection_id,
                        filename,
                        content_type,
                        byte_size,
                        checksum_sha256,
                        storage_path,
                        status,
                        error_message,
                        created_at,
                        updated_at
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
                """
                SELECT
                    id,
                    collection_id,
                    filename,
                    content_type,
                    byte_size,
                    checksum_sha256,
                    storage_path,
                    status,
                    error_message,
                    created_at,
                    updated_at
                FROM documents
                WHERE collection_id = %s AND id = %s
                """,
                (collection_id, document_id),
            )
            row = cursor.fetchone()
    if row is None:
        raise NotFoundError("Document not found")
    return _document_from_row(row)


def list_documents(
    collection_id: UUID,
    connection: psycopg.Connection | None = None,
) -> list[Document]:
    with _read_connection(connection) as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                """
                SELECT
                    id,
                    collection_id,
                    filename,
                    content_type,
                    byte_size,
                    checksum_sha256,
                    storage_path,
                    status,
                    error_message,
                    created_at,
                    updated_at
                FROM documents
                WHERE collection_id = %s
                ORDER BY created_at, id
                """,
                (collection_id,),
            )
            rows = cursor.fetchall()
    return [_document_from_row(row) for row in rows]


def update_document(
    collection_id: UUID,
    document_id: UUID,
    *,
    filename: str | None = None,
    content_type: str | None = None,
    byte_size: int | None = None,
    checksum_sha256: str | None = None,
    storage_path: str | None = None,
    status: str | None = None,
    error_message: str | None = None,
    connection: psycopg.Connection | None = None,
) -> Document:
    current = get_document(collection_id, document_id, connection=connection)
    try:
        with _write_connection(connection) as conn:
            with conn.cursor(row_factory=dict_row) as cursor:
                cursor.execute(
                    """
                    UPDATE documents
                    SET
                        filename = %s,
                        content_type = %s,
                        byte_size = %s,
                        checksum_sha256 = %s,
                        storage_path = %s,
                        status = %s,
                        error_message = %s
                    WHERE collection_id = %s AND id = %s
                    RETURNING
                        id,
                        collection_id,
                        filename,
                        content_type,
                        byte_size,
                        checksum_sha256,
                        storage_path,
                        status,
                        error_message,
                        created_at,
                        updated_at
                    """,
                    (
                        current.filename if filename is None else filename,
                        current.content_type if content_type is None else content_type,
                        current.byte_size if byte_size is None else byte_size,
                        (
                            current.checksum_sha256
                            if checksum_sha256 is None
                            else checksum_sha256
                        ),
                        current.storage_path if storage_path is None else storage_path,
                        current.status if status is None else status,
                        (
                            current.error_message
                            if error_message is None
                            else error_message
                        ),
                        collection_id,
                        document_id,
                    ),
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
                        """
                        INSERT INTO chunks (
                            collection_id,
                            document_id,
                            ordinal,
                            content,
                            embedding
                        )
                        VALUES (%s, %s, %s, %s, %s::vector)
                        RETURNING
                            id,
                            collection_id,
                            document_id,
                            ordinal,
                            content,
                            embedding,
                            created_at,
                            updated_at
                        """,
                        (
                            collection_id,
                            document_id,
                            chunk.ordinal,
                            chunk.content,
                            embedding,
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
                """
                SELECT
                    id,
                    collection_id,
                    document_id,
                    ordinal,
                    content,
                    embedding,
                    created_at,
                    updated_at
                FROM chunks
                WHERE collection_id = %s AND document_id = %s
                ORDER BY ordinal, id
                """,
                (collection_id, document_id),
            )
            rows = cursor.fetchall()
    return [_chunk_from_row(row) for row in rows]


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
