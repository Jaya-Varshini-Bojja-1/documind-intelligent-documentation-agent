from __future__ import annotations

import contextlib
import hashlib
import shutil
from uuid import UUID

import pytest
from app.db import open_pool, pooled_connection
from app.evaluation.corpus import (
    _delete_evaluation_document,
    _document_by_filename,
    ensure_evaluation_collection,
    ingest_corpus,
    list_evaluation_storage_orphans,
    recover_evaluation_storage_orphans,
)
from app.evaluation.errors import CorpusCleanupError, CorpusError, DatasetError
from app.evaluation.store import list_locator_resolutions, replace_locator_resolutions
from app.ingest.pipeline import ingest_upload
from app.repositories import (
    delete_document,
    get_default_collection,
    get_document,
    list_chunks,
    list_documents,
)
from app.storage import FileStorage, StorageError

from tests.helpers_ask import make_settings
from tests.helpers_eval import fake_embeddings

TARGET_FILENAME = "nimbus-authentication.md"


@pytest.mark.integration
def test_ingest_corpus_is_idempotent_and_leaves_default_untouched(
    postgres_ready, db_conn, tmp_path
) -> None:
    open_pool()
    default = get_default_collection(connection=db_conn)
    before = list_documents(default.id, connection=db_conn)
    first = ingest_corpus(embeddings=fake_embeddings(), connection=db_conn)
    second = ingest_corpus(embeddings=fake_embeddings(), connection=db_conn)
    after = list_documents(default.id, connection=db_conn)
    assert first["ingested"] >= 1
    assert second["ingested"] == 0
    assert second["skipped"] == first["ingested"] + first["skipped"]
    assert first["resolved_locators"] > 0
    assert [(item.filename, item.id) for item in before] == [
        (item.filename, item.id) for item in after
    ]


def test_ingest_validates_dataset_before_corpus_mutation(monkeypatch) -> None:
    def boom(*_args, **_kwargs):
        raise DatasetError("invalid dataset")

    def mutated(**_kwargs):
        raise AssertionError("corpus mutation started before validation")

    monkeypatch.setattr("app.evaluation.corpus.validate_dataset", boom)
    monkeypatch.setattr("app.evaluation.corpus.ensure_evaluation_collection", mutated)
    with pytest.raises(DatasetError, match="invalid dataset"):
        ingest_corpus()


@pytest.mark.integration
def test_checksum_conflict_is_detected_before_document_deletion(
    postgres_ready, db_conn, monkeypatch
) -> None:
    open_pool()
    ingest_corpus(embeddings=fake_embeddings(), connection=db_conn)
    collection = ensure_evaluation_collection(connection=db_conn)
    before = [
        (item.filename, item.id, item.checksum_sha256)
        for item in list_documents(collection.id, connection=db_conn)
    ]
    documents = list_documents(collection.id, connection=db_conn)
    other = documents[1]

    def fake_current(collection_id, filename, connection=None):
        row = _document_by_filename(collection_id, filename, connection=connection)
        if row is None:
            return None
        changed = dict(row)
        changed["checksum_sha256"] = "0" * 64
        return changed

    def fake_checksum(collection_id, checksum, connection=None):
        return other

    def fail_delete(*_args, **_kwargs):
        raise AssertionError("document deleted before checksum conflict")

    def fail_ingest(*_args, **_kwargs):
        raise AssertionError("replacement ingest started before checksum conflict")

    monkeypatch.setattr("app.evaluation.corpus.validate_dataset", lambda *_a, **_k: {})
    monkeypatch.setattr(
        "app.evaluation.corpus._ready_document_matching_checksum",
        lambda *_a, **_k: None,
    )
    monkeypatch.setattr("app.evaluation.corpus._document_by_filename", fake_current)
    monkeypatch.setattr("app.evaluation.corpus.get_document_by_checksum", fake_checksum)
    monkeypatch.setattr(
        "app.evaluation.corpus._delete_evaluation_document", fail_delete
    )
    monkeypatch.setattr("app.evaluation.corpus.ingest_upload", fail_ingest)
    with pytest.raises(CorpusError, match="checksum already exists"):
        ingest_corpus(embeddings=fake_embeddings(), connection=db_conn)
    after = [
        (item.filename, item.id, item.checksum_sha256)
        for item in list_documents(collection.id, connection=db_conn)
    ]
    assert after == before


def _resolution_keys(rows: list[dict]) -> list[tuple]:
    return sorted(
        (row["question_id"], str(row["chunk_id"]), row["match_count"]) for row in rows
    )


@pytest.mark.integration
def test_locator_replace_rolls_back_on_insert_failure(postgres_ready, db_conn) -> None:
    open_pool()
    summary = ingest_corpus(embeddings=fake_embeddings(), connection=db_conn)
    collection_id = UUID(str(summary["collection_id"]))
    original = list_locator_resolutions(collection_id, connection=db_conn)
    assert original
    with pytest.raises(Exception):
        replace_locator_resolutions(
            collection_id,
            corpus_sha256="a" * 64,
            dataset_sha256="b" * 64,
            rows=[
                {
                    "question_id": original[0]["question_id"],
                    "locator": original[0]["locator"],
                    "chunk_id": original[0]["chunk_id"],
                    "match_count": 1,
                },
                {
                    "question_id": "broken",
                    "locator": {"filename": "x.md"},
                    "chunk_id": None,
                    "match_count": -1,
                },
            ],
            connection=db_conn,
        )
    restored = list_locator_resolutions(collection_id, connection=db_conn)
    assert _resolution_keys(restored) == _resolution_keys(original)

    with pytest.raises(Exception):
        replace_locator_resolutions(
            collection_id,
            corpus_sha256="a" * 64,
            dataset_sha256="b" * 64,
            rows=[
                {
                    "question_id": "broken",
                    "locator": {"filename": "x.md"},
                    "chunk_id": None,
                    "match_count": -1,
                }
            ],
        )
    restored_again = list_locator_resolutions(collection_id, connection=db_conn)
    assert _resolution_keys(restored_again) == _resolution_keys(original)


class _FailingEmbeddings:
    def embed_texts(self, texts):
        raise RuntimeError("embedding failed")


class _FailingDeleteStorage(FileStorage):
    def __init__(self, root, fail_path: str) -> None:
        super().__init__(root)
        self.fail_path = fail_path

    def delete(self, storage_path: str) -> None:
        if storage_path == self.fail_path:
            raise StorageError("Failed to delete stored file")
        super().delete(storage_path)


def _copy_corpus(settings, tmp_path):
    destination = tmp_path / "corpus"
    shutil.copytree(settings.eval_corpus_dir, destination)
    return destination


def _ready_document(collection_id, filename, connection):
    matches = [
        document
        for document in list_documents(collection_id, connection=connection)
        if document.filename == filename and document.status == "ready"
    ]
    assert len(matches) == 1
    return matches[0]


def _chunk_snapshot(collection_id, document_id, connection):
    return [
        (chunk.ordinal, chunk.content, chunk.heading_path)
        for chunk in list_chunks(collection_id, document_id, connection=connection)
    ]


@pytest.mark.integration
def test_failed_replacement_preserves_original_document(
    postgres_ready, db_conn, monkeypatch, tmp_path
) -> None:
    open_pool()
    settings = make_settings(monkeypatch)
    corpus_dir = _copy_corpus(settings, tmp_path)
    settings = settings.model_copy(update={"eval_corpus_dir": corpus_dir})
    storage = FileStorage(tmp_path / "uploads")
    ingest_corpus(
        settings=settings,
        embeddings=fake_embeddings(),
        storage=storage,
        connection=db_conn,
    )
    collection = ensure_evaluation_collection(connection=db_conn)
    original = _ready_document(collection.id, TARGET_FILENAME, db_conn)
    original_chunks = _chunk_snapshot(collection.id, original.id, db_conn)
    original_bytes = storage.read_bytes(original.storage_path)
    target = corpus_dir / TARGET_FILENAME
    target.write_text(
        target.read_text(encoding="utf-8") + "\nReplacement should fail.\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("app.evaluation.corpus.validate_dataset", lambda *_a, **_k: {})
    with pytest.raises(RuntimeError, match="embedding failed"):
        ingest_corpus(
            settings=settings,
            embeddings=_FailingEmbeddings(),
            storage=storage,
            connection=db_conn,
        )
    restored = get_document(collection.id, original.id, connection=db_conn)
    assert restored.status == "ready"
    assert restored.filename == original.filename
    assert restored.checksum_sha256 == original.checksum_sha256
    assert restored.storage_path == original.storage_path
    assert restored.byte_size == original.byte_size
    assert restored.content_type == original.content_type
    assert restored.extracted_text == original.extracted_text
    assert _chunk_snapshot(collection.id, original.id, db_conn) == original_chunks
    assert storage.read_bytes(original.storage_path) == original_bytes
    ready = [
        document
        for document in list_documents(collection.id, connection=db_conn)
        if document.filename == TARGET_FILENAME and document.status == "ready"
    ]
    assert [document.id for document in ready] == [original.id]


@pytest.mark.integration
def test_successful_replacement_leaves_one_ready_document(
    postgres_ready, db_conn, monkeypatch, tmp_path
) -> None:
    open_pool()
    settings = make_settings(monkeypatch)
    corpus_dir = _copy_corpus(settings, tmp_path)
    settings = settings.model_copy(update={"eval_corpus_dir": corpus_dir})
    storage = FileStorage(tmp_path / "uploads")
    ingest_corpus(
        settings=settings,
        embeddings=fake_embeddings(),
        storage=storage,
        connection=db_conn,
    )
    collection = ensure_evaluation_collection(connection=db_conn)
    original = _ready_document(collection.id, TARGET_FILENAME, db_conn)
    original_path = original.storage_path
    target = corpus_dir / TARGET_FILENAME
    updated = target.read_text(encoding="utf-8") + "\nReplacement marker.\n"
    target.write_text(updated, encoding="utf-8")
    new_checksum = hashlib.sha256(updated.encode("utf-8")).hexdigest()
    monkeypatch.setattr("app.evaluation.corpus.validate_dataset", lambda *_a, **_k: {})
    summary = ingest_corpus(
        settings=settings,
        embeddings=fake_embeddings(),
        storage=storage,
        connection=db_conn,
    )
    assert summary["replaced"] >= 1
    replacement = _ready_document(collection.id, TARGET_FILENAME, db_conn)
    assert replacement.id != original.id
    assert replacement.checksum_sha256 == new_checksum
    assert replacement.status == "ready"
    assert storage.read_bytes(replacement.storage_path) == updated.encode("utf-8")
    with pytest.raises(Exception):
        get_document(collection.id, original.id, connection=db_conn)
    with pytest.raises(Exception):
        storage.read_bytes(original_path)
    ready_for_name = [
        document
        for document in list_documents(collection.id, connection=db_conn)
        if document.filename == TARGET_FILENAME and document.status == "ready"
    ]
    assert len(ready_for_name) == 1


@pytest.mark.integration
def test_storage_cleanup_failure_does_not_dangle_document_row(
    postgres_ready, db_conn, monkeypatch, tmp_path
) -> None:
    open_pool()
    settings = make_settings(monkeypatch)
    corpus_dir = _copy_corpus(settings, tmp_path)
    settings = settings.model_copy(update={"eval_corpus_dir": corpus_dir})
    storage_root = tmp_path / "uploads"
    storage = FileStorage(storage_root)
    ingest_corpus(
        settings=settings,
        embeddings=fake_embeddings(),
        storage=storage,
        connection=db_conn,
    )
    collection = ensure_evaluation_collection(connection=db_conn)
    original = _ready_document(collection.id, TARGET_FILENAME, db_conn)
    original_path = original.storage_path
    target = corpus_dir / TARGET_FILENAME
    target.write_text(
        target.read_text(encoding="utf-8") + "\nReplacement marker.\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("app.evaluation.corpus.validate_dataset", lambda *_a, **_k: {})
    failing_storage = _FailingDeleteStorage(storage_root, original_path)
    with pytest.raises(CorpusCleanupError) as caught:
        ingest_corpus(
            settings=settings,
            embeddings=fake_embeddings(),
            storage=failing_storage,
            connection=db_conn,
        )
    error = caught.value
    assert error.storage_path == original_path
    assert error.document_id == original.id
    assert error.collection_id == collection.id
    assert original_path in str(error)
    replacement = _ready_document(collection.id, TARGET_FILENAME, db_conn)
    assert replacement.id != original.id
    assert replacement.storage_path
    assert failing_storage.read_bytes(replacement.storage_path)
    with pytest.raises(Exception):
        get_document(collection.id, original.id, connection=db_conn)
    assert failing_storage.read_bytes(original_path)
    for document in list_documents(collection.id, connection=db_conn):
        if document.storage_path:
            failing_storage.read_bytes(document.storage_path)

    orphans = list_evaluation_storage_orphans(collection.id, connection=db_conn)
    assert len(orphans) == 1
    assert orphans[0]["collection_id"] == str(collection.id)
    assert orphans[0]["document_id"] == str(original.id)
    assert orphans[0]["storage_path"] == original_path

    recovered = recover_evaluation_storage_orphans(
        storage=FileStorage(storage_root),
        connection=db_conn,
    )
    assert recovered == 1
    assert list_evaluation_storage_orphans(collection.id, connection=db_conn) == []
    with pytest.raises(Exception):
        FileStorage(storage_root).read_bytes(original_path)


class _FailOnceEmbeddings:
    def __init__(self) -> None:
        self.calls = 0
        self.inner = fake_embeddings()

    def embed_texts(self, texts):
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("embedding failed")
        return self.inner.embed_texts(texts)


@pytest.mark.integration
def test_failed_replacement_retry_succeeds_without_corpus_change(
    postgres_ready, db_conn, monkeypatch, tmp_path
) -> None:
    open_pool()
    settings = make_settings(monkeypatch)
    corpus_dir = _copy_corpus(settings, tmp_path)
    settings = settings.model_copy(update={"eval_corpus_dir": corpus_dir})
    storage = FileStorage(tmp_path / "uploads")
    ingest_corpus(
        settings=settings,
        embeddings=fake_embeddings(),
        storage=storage,
        connection=db_conn,
    )
    collection = ensure_evaluation_collection(connection=db_conn)
    original = _ready_document(collection.id, TARGET_FILENAME, db_conn)
    original_id = original.id
    target = corpus_dir / TARGET_FILENAME
    updated = target.read_text(encoding="utf-8") + "\nReplacement retry marker.\n"
    target.write_text(updated, encoding="utf-8")
    new_checksum = hashlib.sha256(updated.encode("utf-8")).hexdigest()
    monkeypatch.setattr("app.evaluation.corpus.validate_dataset", lambda *_a, **_k: {})
    failing = _FailOnceEmbeddings()
    with pytest.raises(RuntimeError, match="embedding failed"):
        ingest_corpus(
            settings=settings,
            embeddings=failing,
            storage=storage,
            connection=db_conn,
        )
    still_original = get_document(collection.id, original_id, connection=db_conn)
    assert still_original.status == "ready"
    failed = [
        document
        for document in list_documents(collection.id, connection=db_conn)
        if document.filename == TARGET_FILENAME and document.status == "failed"
    ]
    assert failed
    assert failed[0].checksum_sha256 == new_checksum

    summary = ingest_corpus(
        settings=settings,
        embeddings=failing,
        storage=storage,
        connection=db_conn,
    )
    assert summary["replaced"] >= 1
    replacement = _ready_document(collection.id, TARGET_FILENAME, db_conn)
    assert replacement.id != original_id
    assert replacement.checksum_sha256 == new_checksum
    ready_for_name = [
        document
        for document in list_documents(collection.id, connection=db_conn)
        if document.filename == TARGET_FILENAME and document.status == "ready"
    ]
    assert len(ready_for_name) == 1
    with pytest.raises(Exception):
        get_document(collection.id, original_id, connection=db_conn)


@pytest.mark.integration
def test_database_delete_rollback_does_not_remove_storage_file(
    postgres_ready, db_conn, monkeypatch, tmp_path
) -> None:
    open_pool()
    settings = make_settings(monkeypatch)
    corpus_dir = _copy_corpus(settings, tmp_path)
    settings = settings.model_copy(update={"eval_corpus_dir": corpus_dir})
    storage = FileStorage(tmp_path / "uploads")
    ingest_corpus(
        settings=settings,
        embeddings=fake_embeddings(),
        storage=storage,
        connection=db_conn,
    )
    collection = ensure_evaluation_collection(connection=db_conn)
    original = _ready_document(collection.id, TARGET_FILENAME, db_conn)
    original_path = original.storage_path
    original_bytes = storage.read_bytes(original_path)

    def delete_then_rollback(collection_id, document_id, connection=None):
        if document_id != original.id:
            delete_document(collection_id, document_id, connection=connection)
            return
        with pooled_connection() as owned:
            with owned.transaction():
                delete_document(collection_id, document_id, connection=owned)
                raise RuntimeError("database commit failed")

    monkeypatch.setattr("app.evaluation.corpus.delete_document", delete_then_rollback)
    with pytest.raises(RuntimeError, match="database commit failed"):
        _delete_evaluation_document(
            collection,
            original.id,
            original_path,
            storage=storage,
            connection=db_conn,
        )
    restored = get_document(collection.id, original.id, connection=db_conn)
    assert restored.status == "ready"
    assert storage.read_bytes(original_path) == original_bytes
    assert list_evaluation_storage_orphans(collection.id, connection=db_conn) == []


@pytest.mark.integration
def test_orphan_recovery_record_survives_after_exception_handling(
    postgres_ready, db_conn, monkeypatch, tmp_path
) -> None:
    open_pool()
    settings = make_settings(monkeypatch)
    corpus_dir = _copy_corpus(settings, tmp_path)
    settings = settings.model_copy(update={"eval_corpus_dir": corpus_dir})
    storage_root = tmp_path / "uploads"
    storage = FileStorage(storage_root)
    ingest_corpus(
        settings=settings,
        embeddings=fake_embeddings(),
        storage=storage,
        connection=db_conn,
    )
    collection = ensure_evaluation_collection(connection=db_conn)
    original = _ready_document(collection.id, TARGET_FILENAME, db_conn)
    original_path = original.storage_path
    failing_storage = _FailingDeleteStorage(storage_root, original_path)
    with contextlib.suppress(CorpusCleanupError):
        _delete_evaluation_document(
            collection,
            original.id,
            original_path,
            storage=failing_storage,
            connection=db_conn,
        )
    orphans = list_evaluation_storage_orphans(collection.id, connection=db_conn)
    assert len(orphans) == 1
    assert orphans[0]["collection_id"] == str(collection.id)
    assert orphans[0]["document_id"] == str(original.id)
    assert orphans[0]["storage_path"] == original_path
    with pytest.raises(Exception):
        get_document(collection.id, original.id, connection=db_conn)
    assert failing_storage.read_bytes(original_path)


@pytest.mark.integration
def test_interrupted_successful_replacement_is_reconciled_on_retry(
    postgres_ready, db_conn, monkeypatch, tmp_path
) -> None:
    open_pool()
    settings = make_settings(monkeypatch)
    corpus_dir = _copy_corpus(settings, tmp_path)
    settings = settings.model_copy(update={"eval_corpus_dir": corpus_dir})
    storage = FileStorage(tmp_path / "uploads")
    ingest_corpus(
        settings=settings,
        embeddings=fake_embeddings(),
        storage=storage,
        connection=db_conn,
    )
    collection = ensure_evaluation_collection(connection=db_conn)
    original = _ready_document(collection.id, TARGET_FILENAME, db_conn)
    original_path = original.storage_path
    target = corpus_dir / TARGET_FILENAME
    updated = target.read_text(encoding="utf-8") + "\nInterrupted replacement.\n"
    target.write_text(updated, encoding="utf-8")
    new_checksum = hashlib.sha256(updated.encode("utf-8")).hexdigest()
    replacement = ingest_upload(
        TARGET_FILENAME,
        updated.encode("utf-8"),
        collection_id=collection.id,
        storage=storage,
        embeddings=fake_embeddings(),
    )
    assert replacement.status == "ready"
    assert replacement.id != original.id
    ready_before_retry = [
        document
        for document in list_documents(collection.id, connection=db_conn)
        if document.filename == TARGET_FILENAME and document.status == "ready"
    ]
    assert {document.id for document in ready_before_retry} == {
        original.id,
        replacement.id,
    }

    monkeypatch.setattr("app.evaluation.corpus.validate_dataset", lambda *_a, **_k: {})

    def fail_ingest(*_args, **_kwargs):
        raise AssertionError("retry ingested a duplicate replacement")

    monkeypatch.setattr("app.evaluation.corpus.ingest_upload", fail_ingest)
    summary = ingest_corpus(
        settings=settings,
        embeddings=fake_embeddings(),
        storage=storage,
        connection=db_conn,
    )
    assert summary["replaced"] >= 1
    kept = _ready_document(collection.id, TARGET_FILENAME, db_conn)
    assert kept.id == replacement.id
    assert kept.checksum_sha256 == new_checksum
    with pytest.raises(Exception):
        get_document(collection.id, original.id, connection=db_conn)
    with pytest.raises(Exception):
        storage.read_bytes(original_path)
    assert storage.read_bytes(kept.storage_path) == updated.encode("utf-8")


def test_reserved_orphan_prefix_is_rejected_before_corpus_mutation(
    monkeypatch, tmp_path
) -> None:
    settings = make_settings(monkeypatch)
    corpus_dir = _copy_corpus(settings, tmp_path)
    (corpus_dir / "__eval_orphan__notes.md").write_text(
        "reserved filename\n",
        encoding="utf-8",
    )
    settings = settings.model_copy(update={"eval_corpus_dir": corpus_dir})

    def mutated(**_kwargs):
        raise AssertionError("corpus mutation started before validation")

    monkeypatch.setattr("app.evaluation.corpus.ensure_evaluation_collection", mutated)
    monkeypatch.setattr(
        "app.evaluation.corpus.recover_evaluation_storage_orphans", mutated
    )
    with pytest.raises(DatasetError, match="reserved prefix"):
        ingest_corpus(settings=settings)
