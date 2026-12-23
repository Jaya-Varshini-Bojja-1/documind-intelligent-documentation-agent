from uuid import uuid4

import psycopg
import pytest
from app import repositories
from app.db import open_pool
from app.repositories import (
    ChunkInsert,
    ConflictError,
    NotFoundError,
    create_collection,
    create_document,
    delete_document,
    get_default_collection,
    get_document,
    insert_chunks,
    list_chunks,
    list_documents,
    update_document,
)

pytestmark = pytest.mark.integration


def test_default_collection_and_extra_collection(
    db_conn: psycopg.Connection, unique_slug: str
) -> None:
    default = get_default_collection(connection=db_conn)
    assert default.slug == "default"
    assert default.is_default is True
    extra = create_collection(unique_slug, "Isolation", connection=db_conn)
    assert extra.is_default is False
    assert extra.slug == unique_slug
    assert not hasattr(repositories, "delete_collection")


def test_document_and_chunk_lifecycle(db_conn: psycopg.Connection) -> None:
    default = get_default_collection(connection=db_conn)
    document = create_document(
        default.id,
        "notes.md",
        content_type="text/markdown",
        byte_size=2048,
        checksum_sha256="abc",
        storage_path="uploads/notes.md",
        status="pending",
        connection=db_conn,
    )
    fetched = get_document(default.id, document.id, connection=db_conn)
    assert fetched.storage_path == "uploads/notes.md"
    assert fetched.byte_size == 2048
    listed = list_documents(default.id, connection=db_conn)
    assert [item.id for item in listed] == [document.id]

    updated = update_document(
        default.id,
        document.id,
        status="ready",
        connection=db_conn,
    )
    assert updated.status == "ready"
    assert updated.created_at == document.created_at
    assert updated.updated_at >= document.updated_at

    chunks = insert_chunks(
        default.id,
        document.id,
        [
            ChunkInsert(ordinal=0, content="first"),
            ChunkInsert(ordinal=1, content="second"),
        ],
        connection=db_conn,
    )
    assert [chunk.ordinal for chunk in chunks] == [0, 1]
    stored = list_chunks(default.id, document.id, connection=db_conn)
    assert [chunk.content for chunk in stored] == ["first", "second"]

    delete_document(default.id, document.id, connection=db_conn)
    with pytest.raises(NotFoundError):
        get_document(default.id, document.id, connection=db_conn)
    remaining = db_conn.execute(
        "SELECT count(*) FROM chunks WHERE document_id = %s",
        (document.id,),
    ).fetchone()
    assert remaining == (0,)


def test_collection_isolation(db_conn: psycopg.Connection, unique_slug: str) -> None:
    default = get_default_collection(connection=db_conn)
    other = create_collection(unique_slug, "Other", connection=db_conn)
    document = create_document(
        default.id, "private.txt", status="ready", connection=db_conn
    )
    with pytest.raises(NotFoundError):
        get_document(other.id, document.id, connection=db_conn)
    with pytest.raises(NotFoundError):
        delete_document(other.id, document.id, connection=db_conn)
    still_there = get_document(default.id, document.id, connection=db_conn)
    assert still_there.id == document.id
    assert list_documents(other.id, connection=db_conn) == []


def test_list_chunks_collection_isolation(
    db_conn: psycopg.Connection, unique_slug: str
) -> None:
    default = get_default_collection(connection=db_conn)
    other = create_collection(unique_slug, "Other", connection=db_conn)
    document = create_document(
        default.id, "private-chunks.txt", status="ready", connection=db_conn
    )
    insert_chunks(
        default.id,
        document.id,
        [ChunkInsert(ordinal=0, content="secret")],
        connection=db_conn,
    )
    with pytest.raises(NotFoundError):
        list_chunks(other.id, document.id, connection=db_conn)
    visible = list_chunks(default.id, document.id, connection=db_conn)
    assert [chunk.content for chunk in visible] == ["secret"]


def test_failed_chunk_batch_rolls_back(db_conn: psycopg.Connection) -> None:
    default = get_default_collection(connection=db_conn)
    document = create_document(
        default.id, "rollback.txt", status="ready", connection=db_conn
    )
    db_conn.autocommit = False
    try:
        with pytest.raises(ConflictError):
            insert_chunks(
                default.id,
                document.id,
                [
                    ChunkInsert(ordinal=0, content="one"),
                    ChunkInsert(ordinal=0, content="duplicate"),
                ],
                connection=db_conn,
            )
        db_conn.rollback()
    finally:
        db_conn.autocommit = True
    remaining = db_conn.execute(
        "SELECT count(*) FROM chunks WHERE document_id = %s",
        (document.id,),
    ).fetchone()
    assert remaining == (0,)


def test_delete_document_leaves_other_chunks(db_conn: psycopg.Connection) -> None:
    default = get_default_collection(connection=db_conn)
    first = create_document(default.id, "one.txt", status="ready", connection=db_conn)
    second = create_document(default.id, "two.txt", status="ready", connection=db_conn)
    insert_chunks(
        default.id,
        first.id,
        [ChunkInsert(ordinal=0, content="keep-or-delete")],
        connection=db_conn,
    )
    insert_chunks(
        default.id,
        second.id,
        [ChunkInsert(ordinal=0, content="keep")],
        connection=db_conn,
    )
    delete_document(default.id, first.id, connection=db_conn)
    leftover_first = db_conn.execute(
        "SELECT count(*) FROM chunks WHERE document_id = %s",
        (first.id,),
    ).fetchone()
    leftover_second = list_chunks(default.id, second.id, connection=db_conn)
    assert leftover_first == (0,)
    assert [chunk.content for chunk in leftover_second] == ["keep"]


def test_missing_document_is_not_found(db_conn: psycopg.Connection) -> None:
    default = get_default_collection(connection=db_conn)
    with pytest.raises(NotFoundError):
        get_document(default.id, uuid4(), connection=db_conn)


def test_pool_backed_repository_operations(
    db_conn: psycopg.Connection, unique_slug: str
) -> None:
    open_pool()
    default = get_default_collection()
    extra = create_collection(unique_slug, "Pool Collection")
    document = create_document(
        default.id,
        "pool.md",
        content_type="text/markdown",
        byte_size=1024,
        storage_path="uploads/pool.md",
        status="pending",
    )
    fetched = get_document(default.id, document.id)
    assert fetched.filename == "pool.md"
    assert fetched.storage_path == "uploads/pool.md"
    assert [item.id for item in list_documents(default.id)] == [document.id]

    updated = update_document(default.id, document.id, status="ready")
    assert updated.status == "ready"

    inserted = insert_chunks(
        default.id,
        document.id,
        [
            ChunkInsert(ordinal=0, content="pool-first"),
            ChunkInsert(ordinal=1, content="pool-second"),
        ],
    )
    assert [chunk.content for chunk in inserted] == ["pool-first", "pool-second"]
    assert [chunk.content for chunk in list_chunks(default.id, document.id)] == [
        "pool-first",
        "pool-second",
    ]
    assert extra.is_default is False

    delete_document(default.id, document.id)
    with pytest.raises(NotFoundError):
        get_document(default.id, document.id)
    remaining = db_conn.execute(
        "SELECT count(*) FROM chunks WHERE document_id = %s",
        (document.id,),
    ).fetchone()
    assert remaining == (0,)


def test_pool_backed_insert_chunks_is_atomic(db_conn: psycopg.Connection) -> None:
    open_pool()
    default = get_default_collection()
    document = create_document(default.id, "pool-atomic.txt", status="ready")
    with pytest.raises(ConflictError):
        insert_chunks(
            default.id,
            document.id,
            [
                ChunkInsert(ordinal=0, content="one"),
                ChunkInsert(ordinal=0, content="duplicate"),
            ],
        )
    remaining = db_conn.execute(
        "SELECT count(*) FROM chunks WHERE document_id = %s",
        (document.id,),
    ).fetchone()
    assert remaining == (0,)
