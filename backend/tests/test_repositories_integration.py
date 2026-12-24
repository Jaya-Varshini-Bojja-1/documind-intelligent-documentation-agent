from uuid import uuid4

import psycopg
import pytest
from app import repositories
from app.config import get_settings
from app.db import open_pool
from app.repositories import (
    ChunkInsert,
    ConflictError,
    NotFoundError,
    create_collection,
    create_document,
    delete_chunks,
    delete_document,
    get_collection,
    get_default_collection,
    get_document,
    get_document_by_checksum,
    insert_chunks,
    list_chunks,
    list_documents,
    list_pending_documents,
    touch_ingestion_heartbeat,
    update_document,
)
from psycopg.pq import TransactionStatus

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


def test_get_collection_and_missing_collection(
    db_conn: psycopg.Connection, unique_slug: str
) -> None:
    default = get_default_collection(connection=db_conn)
    fetched = get_collection(default.id, connection=db_conn)
    assert fetched.id == default.id
    extra = create_collection(unique_slug, "Lookup", connection=db_conn)
    assert get_collection(extra.id, connection=db_conn).slug == unique_slug
    with pytest.raises(NotFoundError, match="Collection not found"):
        get_collection(uuid4(), connection=db_conn)


def test_document_ingestion_fields_and_checksum_lookup(
    db_conn: psycopg.Connection, unique_slug: str
) -> None:
    default = get_default_collection(connection=db_conn)
    other = create_collection(unique_slug, "Other", connection=db_conn)
    document = create_document(
        default.id,
        "guide.md",
        checksum_sha256="checksum-1",
        status="pending",
        connection=db_conn,
    )
    assert document.extracted_text is None
    assert document.ingestion_heartbeat_at is not None

    found = get_document_by_checksum(default.id, "checksum-1", connection=db_conn)
    assert found is not None
    assert found.id == document.id
    assert get_document_by_checksum(other.id, "checksum-1", connection=db_conn) is None

    updated = update_document(
        default.id,
        document.id,
        extracted_text="Normalized body",
        status="ready",
        error_message="temporary",
        connection=db_conn,
    )
    assert updated.extracted_text == "Normalized body"
    cleared = update_document(
        default.id,
        document.id,
        clear_error_message=True,
        connection=db_conn,
    )
    assert cleared.error_message is None
    assert cleared.status == "ready"


def test_duplicate_checksum_conflict_and_failed_retry(
    db_conn: psycopg.Connection,
) -> None:
    default = get_default_collection(connection=db_conn)
    first = create_document(
        default.id,
        "one.txt",
        checksum_sha256="dup-checksum",
        status="pending",
        connection=db_conn,
    )
    with pytest.raises(ConflictError):
        create_document(
            default.id,
            "two.txt",
            checksum_sha256="dup-checksum",
            status="ready",
            connection=db_conn,
        )

    update_document(
        default.id,
        first.id,
        status="failed",
        error_message="parse failed",
        connection=db_conn,
    )
    assert (
        get_document_by_checksum(default.id, "dup-checksum", connection=db_conn) is None
    )
    retry = create_document(
        default.id,
        "retry.txt",
        checksum_sha256="dup-checksum",
        status="pending",
        connection=db_conn,
    )
    assert retry.id != first.id


def test_chunk_metadata_heartbeat_and_delete_chunks(
    db_conn: psycopg.Connection, unique_slug: str
) -> None:
    default = get_default_collection(connection=db_conn)
    other = create_collection(unique_slug, "Other", connection=db_conn)
    document = create_document(
        default.id, "api.yaml", status="pending", connection=db_conn
    )
    before = document.ingestion_heartbeat_at
    touched = touch_ingestion_heartbeat(default.id, document.id, connection=db_conn)
    assert touched.ingestion_heartbeat_at is not None
    assert before is not None
    assert touched.ingestion_heartbeat_at >= before
    with pytest.raises(NotFoundError):
        touch_ingestion_heartbeat(other.id, document.id, connection=db_conn)

    inserted = insert_chunks(
        default.id,
        document.id,
        [
            ChunkInsert(
                ordinal=0,
                content="GET /pets",
                heading_path="Pets",
                page_number=2,
                section_kind="openapi_operation",
                openapi_method="GET",
                openapi_path="/pets",
                openapi_operation_id="listPets",
            )
        ],
        connection=db_conn,
    )
    stored = list_chunks(default.id, document.id, connection=db_conn)
    assert stored[0].heading_path == "Pets"
    assert stored[0].page_number == 2
    assert stored[0].section_kind == "openapi_operation"
    assert stored[0].openapi_method == "GET"
    assert stored[0].openapi_path == "/pets"
    assert stored[0].openapi_operation_id == "listPets"
    assert inserted[0].id == stored[0].id

    with pytest.raises(NotFoundError):
        delete_chunks(other.id, document.id, connection=db_conn)
    deleted = delete_chunks(default.id, document.id, connection=db_conn)
    assert deleted == 1
    assert list_chunks(default.id, document.id, connection=db_conn) == []
    still_there = get_document(default.id, document.id, connection=db_conn)
    assert still_there.id == document.id


def test_list_pending_documents_includes_collection_id(
    db_conn: psycopg.Connection, unique_slug: str
) -> None:
    default = get_default_collection(connection=db_conn)
    other = create_collection(unique_slug, "Pending Other", connection=db_conn)
    pending_default = create_document(
        default.id, "pending-a.txt", status="pending", connection=db_conn
    )
    pending_other = create_document(
        other.id, "pending-b.txt", status="pending", connection=db_conn
    )
    create_document(default.id, "ready.txt", status="ready", connection=db_conn)

    pending = list_pending_documents(connection=db_conn)
    pending_ids = {item.id for item in pending}
    assert pending_default.id in pending_ids
    assert pending_other.id in pending_ids
    assert all(item.status == "pending" for item in pending)
    assert {item.collection_id for item in pending} >= {default.id, other.id}


def test_pool_backed_checksum_and_chunk_cleanup(db_conn: psycopg.Connection) -> None:
    open_pool()
    default = get_default_collection()
    document = create_document(
        default.id,
        "pool-checksum.txt",
        checksum_sha256="pool-checksum",
        status="pending",
    )
    found = get_document_by_checksum(default.id, "pool-checksum")
    assert found is not None
    assert found.id == document.id
    insert_chunks(
        default.id,
        document.id,
        [ChunkInsert(ordinal=0, content="partial", heading_path="Intro")],
    )
    deleted = delete_chunks(default.id, document.id)
    assert deleted == 1
    update_document(
        default.id,
        document.id,
        status="failed",
        error_message="Ingestion was interrupted",
    )
    failed = get_document(default.id, document.id)
    assert failed.status == "failed"
    assert failed.error_message == "Ingestion was interrupted"
    assert list_chunks(default.id, document.id) == []
    remaining = db_conn.execute(
        "SELECT count(*) FROM chunks WHERE document_id = %s",
        (document.id,),
    ).fetchone()
    assert remaining == (0,)


def test_update_document_only_writes_supplied_fields(
    db_conn: psycopg.Connection,
) -> None:
    default = get_default_collection(connection=db_conn)
    document = create_document(
        default.id,
        "partial.txt",
        checksum_sha256="partial-1",
        status="pending",
        connection=db_conn,
    )
    primed = update_document(
        default.id,
        document.id,
        extracted_text="kept body",
        error_message="kept warning",
        connection=db_conn,
    )
    updated = update_document(
        default.id,
        document.id,
        status="ready",
        connection=db_conn,
    )
    assert updated.status == "ready"
    assert updated.extracted_text == "kept body"
    assert updated.error_message == "kept warning"
    assert updated.checksum_sha256 == "partial-1"
    assert updated.ingestion_heartbeat_at == primed.ingestion_heartbeat_at

    cleared = update_document(
        default.id,
        document.id,
        extracted_text=None,
        ingestion_heartbeat_at=None,
        connection=db_conn,
    )
    assert cleared.extracted_text is None
    assert cleared.ingestion_heartbeat_at is None
    assert cleared.status == "ready"
    assert cleared.error_message == "kept warning"


def test_pool_backed_duplicate_checksum_conflict(
    db_conn: psycopg.Connection,
) -> None:
    open_pool()
    default = get_default_collection()
    first = create_document(
        default.id,
        "pool-one.txt",
        checksum_sha256="pool-dup",
        status="pending",
    )
    with pytest.raises(ConflictError):
        create_document(
            default.id,
            "pool-two.txt",
            checksum_sha256="pool-dup",
            status="ready",
        )
    fetched = get_document(default.id, first.id)
    assert fetched.filename == "pool-one.txt"
    assert [item.id for item in list_documents(default.id)] == [first.id]
    retry = update_document(default.id, first.id, status="failed")
    assert retry.status == "failed"
    second = create_document(
        default.id,
        "pool-retry.txt",
        checksum_sha256="pool-dup",
        status="pending",
    )
    assert second.id != first.id


def test_autocommit_connection_duplicate_checksum_conflict(
    db_conn: psycopg.Connection,
) -> None:
    default = get_default_collection(connection=db_conn)
    first = create_document(
        default.id,
        "auto-one.txt",
        checksum_sha256="auto-dup",
        status="pending",
        connection=db_conn,
    )
    with pytest.raises(ConflictError):
        create_document(
            default.id,
            "auto-two.txt",
            checksum_sha256="auto-dup",
            status="ready",
            connection=db_conn,
        )
    still_there = get_document(default.id, first.id, connection=db_conn)
    assert still_there.id == first.id
    updated = update_document(
        default.id,
        first.id,
        status="ready",
        connection=db_conn,
    )
    assert updated.status == "ready"


def test_caller_owned_transaction_survives_duplicate_conflict(
    db_conn: psycopg.Connection,
) -> None:
    default = get_default_collection(connection=db_conn)
    connection = psycopg.connect(get_settings().database_url, autocommit=False)
    observer = psycopg.connect(get_settings().database_url, autocommit=True)
    try:
        first = create_document(
            default.id,
            "txn-one.txt",
            checksum_sha256="txn-dup",
            status="pending",
            connection=connection,
        )
        visible_before = observer.execute(
            "SELECT count(*) FROM documents WHERE id = %s",
            (first.id,),
        ).fetchone()
        assert visible_before == (0,)
        assert connection.info.transaction_status == TransactionStatus.INTRANS

        with pytest.raises(ConflictError):
            create_document(
                default.id,
                "txn-two.txt",
                checksum_sha256="txn-dup",
                status="ready",
                connection=connection,
            )

        assert connection.info.transaction_status == TransactionStatus.INERROR
        visible_after = observer.execute(
            "SELECT count(*) FROM documents WHERE id = %s",
            (first.id,),
        ).fetchone()
        assert visible_after == (0,)

        connection.rollback()
        assert connection.info.transaction_status == TransactionStatus.IDLE
        recovered = create_document(
            default.id,
            "txn-recovered.txt",
            checksum_sha256="txn-dup",
            status="pending",
            connection=connection,
        )
        connection.commit()
        stored = get_document(default.id, recovered.id, connection=db_conn)
        assert stored.filename == "txn-recovered.txt"
    finally:
        if connection.info.transaction_status != TransactionStatus.IDLE:
            connection.rollback()
        connection.close()
        observer.close()
