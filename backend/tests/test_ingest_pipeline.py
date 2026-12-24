from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import UUID

import psycopg
import pytest
from app.db import open_pool
from app.ingest.embeddings import EmbeddingProviderError, EmbeddingsClient
from app.ingest.errors import EmptyDocumentError, UnsupportedFormatError
from app.ingest.pipeline import ingest_upload
from app.ingest.recovery import (
    INTERRUPTED_ERROR_MESSAGE,
    recover_inactive_ingestions,
    recover_startup_ingestions,
)
from app.ingest.registry import ACTIVE_INGESTIONS
from app.repositories import (
    ChunkInsert,
    ConflictError,
    create_document,
    get_default_collection,
    get_document,
    insert_chunks,
    list_chunks,
)
from app.storage import FileStorage

pytestmark = pytest.mark.integration

DIMENSIONS = 1536
MODEL = "text-embedding-3-small"
SAMPLE_MARKDOWN = b"# Auth\n\nTokens expire after 3600 seconds.\n"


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


def _vector(seed: float) -> list[float]:
    return [seed + (offset * 0.0001) for offset in range(DIMENSIONS)]


def _success_handler(kwargs: dict[str, Any]) -> SimpleNamespace:
    texts = kwargs["input"]
    return SimpleNamespace(
        data=[
            SimpleNamespace(index=index, embedding=_vector(float(index + 1)))
            for index, _text in enumerate(texts)
        ]
    )


def _embeddings(
    handler: Callable[[dict[str, Any]], Any] | None = None,
) -> EmbeddingsClient:
    return EmbeddingsClient(
        api_key="sk-test",
        model=MODEL,
        timeout_seconds=5.0,
        max_retries=0,
        batch_size=64,
        dimensions=DIMENSIONS,
        client=FakeOpenAI(handler if handler is not None else _success_handler),
        sleeper=lambda _delay: None,
    )


@pytest.fixture
def pipeline_env(
    db_conn: psycopg.Connection, tmp_path: Path
) -> tuple[psycopg.Connection, FileStorage]:
    open_pool()
    ACTIVE_INGESTIONS.clear()
    storage = FileStorage(tmp_path / "uploads")
    try:
        yield db_conn, storage
    finally:
        ACTIVE_INGESTIONS.clear()


def _ingest(
    storage: FileStorage,
    *,
    filename: str = "guide.md",
    content: bytes = SAMPLE_MARKDOWN,
    embeddings: EmbeddingsClient | None = None,
    collection_id: UUID | None = None,
):
    return ingest_upload(
        filename,
        content,
        "text/markdown" if filename.endswith(".md") else "text/plain",
        collection_id=collection_id,
        storage=storage,
        embeddings=embeddings if embeddings is not None else _embeddings(),
    )


def test_successful_ingestion_persists_ready_document_and_chunks(
    pipeline_env: tuple[psycopg.Connection, FileStorage],
) -> None:
    db_conn, storage = pipeline_env
    document = _ingest(storage)
    assert document.status == "ready"
    assert document.error_message is None
    assert document.extracted_text is not None
    assert "Tokens expire after 3600 seconds." in document.extracted_text
    assert document.storage_path is not None
    assert document.ingestion_heartbeat_at is not None
    assert storage.read_bytes(document.storage_path) == SAMPLE_MARKDOWN
    assert document.id not in ACTIVE_INGESTIONS.snapshot()

    chunks = list_chunks(document.collection_id, document.id, connection=db_conn)
    assert chunks
    assert [chunk.ordinal for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.embedding is not None for chunk in chunks)
    assert all(chunk.section_kind is not None for chunk in chunks)
    stored = get_document(document.collection_id, document.id, connection=db_conn)
    assert stored.status == "ready"


def test_ingestion_updates_heartbeat_during_processing(
    pipeline_env: tuple[psycopg.Connection, FileStorage],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_conn, storage = pipeline_env
    seen: list[object] = []
    original = ingest_upload.__globals__["touch_ingestion_heartbeat"]

    def tracking_touch(collection_id: UUID, document_id: UUID, connection=None):
        updated = original(collection_id, document_id, connection=connection)
        seen.append(updated.ingestion_heartbeat_at)
        return updated

    monkeypatch.setattr(
        "app.ingest.pipeline.touch_ingestion_heartbeat",
        tracking_touch,
    )
    document = _ingest(storage)
    persisted = get_document(document.collection_id, document.id, connection=db_conn)
    assert len(seen) >= 2
    assert persisted.ingestion_heartbeat_at is not None
    assert persisted.ingestion_heartbeat_at >= seen[0]


def test_validation_failure_does_not_create_document(
    pipeline_env: tuple[psycopg.Connection, FileStorage],
) -> None:
    db_conn, storage = pipeline_env
    default = get_default_collection(connection=db_conn)
    with pytest.raises(UnsupportedFormatError):
        ingest_upload(
            "payload.exe",
            b"MZ",
            storage=storage,
            embeddings=_embeddings(),
        )
    remaining = db_conn.execute(
        "SELECT count(*) FROM documents WHERE collection_id = %s",
        (default.id,),
    ).fetchone()
    assert remaining == (0,)


def test_extraction_failure_marks_document_failed_and_keeps_original(
    pipeline_env: tuple[psycopg.Connection, FileStorage],
) -> None:
    db_conn, storage = pipeline_env
    with pytest.raises(EmptyDocumentError):
        _ingest(storage, filename="blank.txt", content=b"   \n")
    default = get_default_collection(connection=db_conn)
    row = db_conn.execute(
        """
        SELECT id, status, error_message, storage_path
        FROM documents
        WHERE collection_id = %s
        """,
        (default.id,),
    ).fetchone()
    assert row is not None
    document_id, status, error_message, storage_path = row
    assert status == "failed"
    assert error_message
    assert storage_path is not None
    assert storage.read_bytes(storage_path) == b"   \n"
    assert list_chunks(default.id, document_id, connection=db_conn) == []
    assert document_id not in ACTIVE_INGESTIONS.snapshot()


def test_embedding_failure_cleans_partial_chunks_and_marks_failed(
    pipeline_env: tuple[psycopg.Connection, FileStorage],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_conn, storage = pipeline_env

    def persist_then_fail(document, extracted_text, chunks, vectors) -> None:
        insert_chunks(
            document.collection_id,
            document.id,
            [
                ChunkInsert(
                    ordinal=0,
                    content=chunks[0].content,
                    embedding=vectors[0],
                )
            ],
        )
        raise RuntimeError("persist interrupted")

    monkeypatch.setattr(
        "app.ingest.pipeline._persist_ready_document",
        persist_then_fail,
    )
    with pytest.raises(RuntimeError, match="persist interrupted"):
        _ingest(storage)

    default = get_default_collection(connection=db_conn)
    row = db_conn.execute(
        """
        SELECT id, status, error_message, storage_path
        FROM documents
        WHERE collection_id = %s
        """,
        (default.id,),
    ).fetchone()
    assert row is not None
    document_id, status, error_message, storage_path = row
    assert status == "failed"
    assert error_message == "Document ingestion failed"
    assert storage_path is not None
    assert storage.read_bytes(storage_path) == SAMPLE_MARKDOWN
    assert list_chunks(default.id, document_id, connection=db_conn) == []


def test_embedding_provider_failure_marks_document_failed(
    pipeline_env: tuple[psycopg.Connection, FileStorage],
) -> None:
    db_conn, storage = pipeline_env

    def handler(_kwargs: dict[str, Any]) -> SimpleNamespace:
        raise EmbeddingProviderError("Embedding provider request failed")

    with pytest.raises(EmbeddingProviderError):
        _ingest(storage, embeddings=_embeddings(handler))

    default = get_default_collection(connection=db_conn)
    row = db_conn.execute(
        "SELECT status, error_message FROM documents WHERE collection_id = %s",
        (default.id,),
    ).fetchone()
    assert row == ("failed", "Embedding generation failed")


def test_duplicate_checksum_is_rejected(
    pipeline_env: tuple[psycopg.Connection, FileStorage],
) -> None:
    _db_conn, storage = pipeline_env
    first = _ingest(storage)
    with pytest.raises(ConflictError, match="checksum"):
        _ingest(storage)
    assert first.status == "ready"


def test_startup_recovery_fails_all_pending_regardless_of_heartbeat(
    pipeline_env: tuple[psycopg.Connection, FileStorage],
) -> None:
    db_conn, storage = pipeline_env
    default = get_default_collection(connection=db_conn)
    document = create_document(
        default.id,
        "leftover.md",
        content_type="text/markdown",
        checksum_sha256="startup-checksum",
        status="pending",
        connection=db_conn,
    )
    storage_path = storage.store(
        default.id, document.id, "leftover.md", SAMPLE_MARKDOWN
    )
    db_conn.execute(
        "UPDATE documents SET storage_path = %s WHERE id = %s",
        (storage_path, document.id),
    )
    insert_chunks(
        default.id,
        document.id,
        [ChunkInsert(ordinal=0, content="partial chunk")],
        connection=db_conn,
    )

    recovered = recover_startup_ingestions()
    assert recovered == 1
    failed = get_document(default.id, document.id, connection=db_conn)
    assert failed.status == "failed"
    assert failed.error_message == INTERRUPTED_ERROR_MESSAGE
    assert list_chunks(default.id, document.id, connection=db_conn) == []
    assert storage.read_bytes(storage_path) == SAMPLE_MARKDOWN


def test_runtime_recovery_fails_only_inactive_silent_pending_documents(
    pipeline_env: tuple[psycopg.Connection, FileStorage],
) -> None:
    db_conn, storage = pipeline_env
    default = get_default_collection(connection=db_conn)
    stale = create_document(
        default.id,
        "stale.txt",
        checksum_sha256="stale-checksum",
        status="pending",
        connection=db_conn,
    )
    fresh = create_document(
        default.id,
        "fresh.txt",
        checksum_sha256="fresh-checksum",
        status="pending",
        connection=db_conn,
    )
    stale_path = storage.store(default.id, stale.id, "stale.txt", b"stale")
    db_conn.execute(
        """
        UPDATE documents
        SET storage_path = %s,
            ingestion_heartbeat_at = now() - interval '901 seconds'
        WHERE id = %s
        """,
        (stale_path, stale.id),
    )
    insert_chunks(
        default.id,
        stale.id,
        [ChunkInsert(ordinal=0, content="stale partial")],
        connection=db_conn,
    )

    recovered = recover_inactive_ingestions(timeout_seconds=900)
    assert recovered == 1
    interrupted = get_document(default.id, stale.id, connection=db_conn)
    still_pending = get_document(default.id, fresh.id, connection=db_conn)
    assert interrupted.status == "failed"
    assert interrupted.error_message == INTERRUPTED_ERROR_MESSAGE
    assert list_chunks(default.id, stale.id, connection=db_conn) == []
    assert storage.read_bytes(stale_path) == b"stale"
    assert still_pending.status == "pending"


def test_runtime_recovery_never_fails_active_ingestions(
    pipeline_env: tuple[psycopg.Connection, FileStorage],
) -> None:
    db_conn, _storage = pipeline_env
    default = get_default_collection(connection=db_conn)
    document = create_document(
        default.id,
        "active.txt",
        checksum_sha256="active-checksum",
        status="pending",
        connection=db_conn,
    )
    db_conn.execute(
        """
        UPDATE documents
        SET created_at = now() - interval '2 hours',
            ingestion_heartbeat_at = now() - interval '901 seconds'
        WHERE id = %s
        """,
        (document.id,),
    )
    ACTIVE_INGESTIONS.add(document.id)
    try:
        recovered = recover_inactive_ingestions(timeout_seconds=900)
        assert recovered == 0
        current = get_document(default.id, document.id, connection=db_conn)
        assert current.status == "pending"
        assert current.error_message is None
    finally:
        ACTIVE_INGESTIONS.discard(document.id)


def test_runtime_recovery_cannot_interrupt_between_create_and_registration(
    pipeline_env: tuple[psycopg.Connection, FileStorage],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_conn, storage = pipeline_env
    created = threading.Event()
    allow_registration = threading.Event()
    ingestion_running = threading.Event()
    finish_ingestion = threading.Event()
    recovery_finished = threading.Event()
    recovered: list[int] = []
    ingest_errors: list[BaseException] = []

    original_create = ingest_upload.__globals__["create_document"]
    original_extract = ingest_upload.__globals__["extract_document"]

    def delayed_create(*args, **kwargs):
        document = original_create(*args, **kwargs)
        db_conn.execute(
            """
            UPDATE documents
            SET ingestion_heartbeat_at = now() - interval '901 seconds'
            WHERE id = %s
            """,
            (document.id,),
        )
        created.set()
        assert allow_registration.wait(timeout=5)
        return document

    def delayed_extract(*args, **kwargs):
        ingestion_running.set()
        assert finish_ingestion.wait(timeout=5)
        return original_extract(*args, **kwargs)

    monkeypatch.setattr("app.ingest.pipeline.create_document", delayed_create)
    monkeypatch.setattr("app.ingest.pipeline.extract_document", delayed_extract)

    def run_ingest() -> None:
        try:
            _ingest(storage)
        except BaseException as exc:
            ingest_errors.append(exc)

    def run_recovery() -> None:
        recovered.append(recover_inactive_ingestions(timeout_seconds=900))
        recovery_finished.set()

    ingest_thread = threading.Thread(target=run_ingest)
    ingest_thread.start()
    assert created.wait(timeout=5)

    recovery_thread = threading.Thread(target=run_recovery)
    recovery_thread.start()
    assert recovery_finished.wait(timeout=0.3) is False

    allow_registration.set()
    assert ingestion_running.wait(timeout=5)
    recovery_thread.join(timeout=5)
    assert recovery_finished.is_set()
    assert recovered == [0]

    default = get_default_collection(connection=db_conn)
    pending = db_conn.execute(
        "SELECT status, error_message FROM documents WHERE collection_id = %s",
        (default.id,),
    ).fetchone()
    assert pending == ("pending", None)

    finish_ingestion.set()
    ingest_thread.join(timeout=5)
    assert ingest_errors == []
    ready = db_conn.execute(
        "SELECT status FROM documents WHERE collection_id = %s",
        (default.id,),
    ).fetchone()
    assert ready == ("ready",)


def test_failure_cleanup_rolls_back_when_marking_failed_fails(
    pipeline_env: tuple[psycopg.Connection, FileStorage],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_conn, storage = pipeline_env

    def persist_then_fail(document, extracted_text, chunks, vectors) -> None:
        insert_chunks(
            document.collection_id,
            document.id,
            [
                ChunkInsert(
                    ordinal=0,
                    content=chunks[0].content,
                    embedding=vectors[0],
                )
            ],
        )
        raise RuntimeError("persist interrupted")

    original_update = ingest_upload.__globals__["update_document"]

    def fail_failed_status(*args, **kwargs):
        if kwargs.get("status") == "failed":
            raise RuntimeError("cleanup update failed")
        return original_update(*args, **kwargs)

    monkeypatch.setattr(
        "app.ingest.pipeline._persist_ready_document",
        persist_then_fail,
    )
    monkeypatch.setattr("app.ingest.pipeline.update_document", fail_failed_status)

    with pytest.raises(RuntimeError, match="cleanup update failed"):
        _ingest(storage)

    default = get_default_collection(connection=db_conn)
    row = db_conn.execute(
        """
        SELECT id, status, error_message
        FROM documents
        WHERE collection_id = %s
        """,
        (default.id,),
    ).fetchone()
    assert row is not None
    document_id, status, error_message = row
    assert status == "pending"
    assert error_message is None
    assert list_chunks(default.id, document_id, connection=db_conn)


def test_failure_cleanup_rolls_back_when_chunk_deletion_fails(
    pipeline_env: tuple[psycopg.Connection, FileStorage],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_conn, storage = pipeline_env

    def persist_then_fail(document, extracted_text, chunks, vectors) -> None:
        insert_chunks(
            document.collection_id,
            document.id,
            [
                ChunkInsert(
                    ordinal=0,
                    content=chunks[0].content,
                    embedding=vectors[0],
                )
            ],
        )
        raise RuntimeError("persist interrupted")

    def fail_delete(*_args, **_kwargs):
        raise RuntimeError("cleanup delete failed")

    monkeypatch.setattr(
        "app.ingest.pipeline._persist_ready_document",
        persist_then_fail,
    )
    monkeypatch.setattr("app.ingest.pipeline.delete_chunks", fail_delete)

    with pytest.raises(RuntimeError, match="cleanup delete failed"):
        _ingest(storage)

    default = get_default_collection(connection=db_conn)
    row = db_conn.execute(
        """
        SELECT id, status, error_message
        FROM documents
        WHERE collection_id = %s
        """,
        (default.id,),
    ).fetchone()
    assert row is not None
    document_id, status, error_message = row
    assert status == "pending"
    assert error_message is None
    assert list_chunks(default.id, document_id, connection=db_conn)
