"""Idempotent evaluation-collection ingestion and locator resolution."""

from __future__ import annotations

import hashlib
import json
from typing import cast
from uuid import UUID

import psycopg
from psycopg.rows import dict_row

from app.config import Settings, get_settings
from app.db import pooled_connection
from app.evaluation.dataset import (
    RESERVED_CORPUS_FILENAME_PREFIX,
    corpus_sha256,
    load_questions,
    sha256_file,
    validate_dataset,
)
from app.evaluation.errors import CorpusCleanupError, CorpusError
from app.evaluation.locators import (
    MatchableChunk,
    require_unique_resolution,
    resolve_locator,
)
from app.evaluation.store import replace_locator_resolutions
from app.ingest.embeddings import EmbeddingsClient
from app.ingest.pipeline import ingest_upload
from app.repositories import (
    Collection,
    ConflictError,
    NotFoundError,
    create_collection,
    create_document,
    delete_document,
    get_default_collection,
    get_document,
    get_document_by_checksum,
    list_documents,
)
from app.storage import FileStorage, StorageError, StorageNotFoundError

EVAL_COLLECTION_SLUG = "evaluation"
EVAL_COLLECTION_NAME = "Evaluation"
ORPHAN_MARKER_PREFIX = RESERVED_CORPUS_FILENAME_PREFIX
ORPHAN_RECORD_KIND = "evaluation_storage_orphan"


def ensure_evaluation_collection(
    connection: psycopg.Connection | None = None,
) -> Collection:
    default = get_default_collection(connection=connection)
    existing = _get_collection_by_slug(EVAL_COLLECTION_SLUG, connection=connection)
    if existing is None:
        created = create_collection(
            EVAL_COLLECTION_SLUG,
            EVAL_COLLECTION_NAME,
            connection=connection,
        )
        existing = created
    if existing.is_default or existing.id == default.id or existing.slug == "default":
        raise CorpusError("Evaluation collection must not be the default collection")
    return existing


def ingest_corpus(
    *,
    settings: Settings | None = None,
    embeddings: EmbeddingsClient | None = None,
    storage: FileStorage | None = None,
    connection: psycopg.Connection | None = None,
) -> dict[str, object]:
    resolved = settings if settings is not None else get_settings()
    validate_dataset(resolved)
    collection = ensure_evaluation_collection(connection=connection)
    resolved_storage = storage if storage is not None else FileStorage()
    recover_evaluation_storage_orphans(
        storage=resolved_storage,
        connection=connection,
    )
    default = get_default_collection(connection=connection)
    default_before = {
        (document.filename, document.checksum_sha256, document.id)
        for document in list_documents(default.id, connection=connection)
    }
    corpus_dir = resolved.eval_corpus_dir
    manifest_files = sorted(path for path in corpus_dir.iterdir() if path.is_file())
    if not manifest_files:
        raise CorpusError("Evaluation corpus directory is empty")

    skipped = 0
    ingested = 0
    replaced = 0
    expected_names = {path.name for path in manifest_files}

    for path in manifest_files:
        content = path.read_bytes()
        checksum = hashlib.sha256(content).hexdigest()
        desired = _ready_document_matching_checksum(
            collection.id,
            path.name,
            checksum,
            connection=connection,
        )
        if desired is not None:
            retired = _retire_superseded_ready_documents(
                collection,
                filename=path.name,
                keep_id=cast(UUID, desired["id"]),
                storage=resolved_storage,
                connection=connection,
            )
            if retired:
                replaced += retired
            else:
                skipped += 1
            continue
        current = _document_by_filename(collection.id, path.name, connection=connection)
        # Failed and pending rows are excluded from the ready-document checksum
        # contract. A leftover replacement attempt for this filename must not
        # be treated as a conflicting active document on retry.
        _retire_incomplete_replacement_attempts(
            collection,
            filename=path.name,
            checksum=checksum,
            current_id=current["id"] if current is not None else None,
            storage=resolved_storage,
            connection=connection,
        )
        existing_checksum = get_document_by_checksum(
            collection.id, checksum, connection=connection
        )
        if existing_checksum is not None and existing_checksum.filename != path.name:
            raise CorpusError(
                "Evaluation corpus checksum already exists under another filename"
            )
        checksum_owner_differs = existing_checksum is not None and (
            current is None or existing_checksum.id != current["id"]
        )
        if checksum_owner_differs:
            raise CorpusError(
                "Evaluation corpus checksum already exists under another filename"
            )
        # Filename is not unique in the schema, so a replacement can be ingested
        # while the current ready document remains available. The previous
        # document is removed only after the replacement is persisted as ready.
        try:
            replacement = ingest_upload(
                path.name,
                content,
                collection_id=collection.id,
                storage=resolved_storage,
                embeddings=embeddings,
            )
        except ConflictError as exc:
            raise CorpusError("Evaluation corpus ingest conflict") from exc
        if replacement.status != "ready":
            raise CorpusError("Evaluation corpus replacement did not become ready")
        retired = _retire_superseded_ready_documents(
            collection,
            filename=path.name,
            keep_id=replacement.id,
            storage=resolved_storage,
            connection=connection,
        )
        if retired:
            replaced += retired
        ingested += 1

    removed = 0
    for document in list_documents(collection.id, connection=connection):
        if _is_orphan_marker(document.filename):
            continue
        if document.filename not in expected_names or document.status != "ready":
            _delete_evaluation_document(
                collection,
                document.id,
                document.storage_path,
                storage=resolved_storage,
                connection=connection,
            )
            removed += 1

    default_after = {
        (document.filename, document.checksum_sha256, document.id)
        for document in list_documents(default.id, connection=connection)
    }
    if default_after != default_before:
        raise CorpusError("Evaluation ingest mutated the default collection")

    resolutions = resolve_dataset_locators(
        collection.id,
        settings=resolved,
        connection=connection,
    )
    return {
        "collection_id": str(collection.id),
        "ingested": ingested,
        "skipped": skipped,
        "replaced": replaced,
        "removed": removed,
        "resolved_locators": resolutions,
        "corpus_sha256": corpus_sha256(corpus_dir),
        "dataset_sha256": sha256_file(resolved.eval_dataset_path),
    }


def resolve_dataset_locators(
    collection_id: UUID,
    *,
    settings: Settings | None = None,
    connection: psycopg.Connection | None = None,
    include_test: bool = True,
) -> int:
    resolved = settings if settings is not None else get_settings()
    chunks = list_collection_chunks(collection_id, connection=connection)
    questions = load_questions(split="dev", settings=resolved)
    if include_test:
        questions.extend(
            load_questions(split="test", confirm_held_out=True, settings=resolved)
        )
    rows: list[dict[str, object]] = []
    resolved_count = 0
    for question in questions:
        for locator in question.expected_evidence:
            resolution = resolve_locator(locator, chunks)
            match = require_unique_resolution(resolution)
            resolved_count += 1
            rows.append(
                {
                    "question_id": question.id,
                    "locator": locator.model_dump(),
                    "chunk_id": match.chunk_id,
                    "match_count": 1,
                }
            )
    replace_locator_resolutions(
        collection_id,
        corpus_sha256=corpus_sha256(resolved.eval_corpus_dir),
        dataset_sha256=sha256_file(resolved.eval_dataset_path),
        rows=rows,
        connection=connection,
    )
    return resolved_count


def list_collection_chunks(
    collection_id: UUID,
    connection: psycopg.Connection | None = None,
) -> list[MatchableChunk]:
    sql = """
        SELECT
            chunks.id AS chunk_id,
            documents.filename,
            chunks.content,
            chunks.heading_path,
            chunks.page_number,
            chunks.section_kind,
            chunks.openapi_method,
            chunks.openapi_path,
            chunks.openapi_operation_id
        FROM chunks
        INNER JOIN documents
            ON documents.id = chunks.document_id
           AND documents.collection_id = chunks.collection_id
        WHERE chunks.collection_id = %s
          AND documents.status = 'ready'
        ORDER BY documents.filename, chunks.ordinal, chunks.id
    """
    if connection is not None:
        with connection.cursor(row_factory=dict_row) as cursor:
            cursor.execute(sql, (collection_id,))
            rows = cursor.fetchall()
    else:
        with pooled_connection() as owned:
            with owned.cursor(row_factory=dict_row) as cursor:
                cursor.execute(sql, (collection_id,))
                rows = cursor.fetchall()
    return [
        MatchableChunk(
            chunk_id=row["chunk_id"],
            filename=row["filename"],
            content=row["content"],
            heading_path=row["heading_path"],
            page_number=row["page_number"],
            section_kind=row["section_kind"],
            openapi_method=row["openapi_method"],
            openapi_path=row["openapi_path"],
            openapi_operation_id=row["openapi_operation_id"],
        )
        for row in rows
    ]


def list_evaluation_storage_orphans(
    collection_id: UUID,
    connection: psycopg.Connection | None = None,
) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    for document in list_documents(collection_id, connection=connection):
        if not _is_orphan_marker(document.filename):
            continue
        payload = _orphan_payload(document.error_message)
        if payload is None:
            continue
        records.append(
            {
                "collection_id": payload["collection_id"],
                "document_id": payload["document_id"],
                "storage_path": payload["storage_path"],
                "marker_id": str(document.id),
            }
        )
    return records


def recover_evaluation_storage_orphans(
    *,
    storage: FileStorage | None = None,
    connection: psycopg.Connection | None = None,
) -> int:
    """Delete orphaned evaluation files whose document rows are already gone.

    If the document row still exists, the file is left in place and the stale
    recovery record is removed. A missing document row means the file may be
    deleted safely.
    """
    collection = ensure_evaluation_collection(connection=connection)
    resolved_storage = storage if storage is not None else FileStorage()
    recovered = 0
    for record in list_evaluation_storage_orphans(collection.id, connection=connection):
        document_id = UUID(record["document_id"])
        if _document_exists(collection.id, document_id):
            _delete_orphan_marker(collection.id, UUID(record["marker_id"]))
            continue
        try:
            resolved_storage.delete(record["storage_path"])
        except StorageNotFoundError:
            pass
        except StorageError as exc:
            raise CorpusCleanupError(
                collection_id=collection.id,
                document_id=document_id,
                storage_path=record["storage_path"],
            ) from exc
        _delete_orphan_marker(collection.id, UUID(record["marker_id"]))
        recovered += 1
    return recovered


def _get_collection_by_slug(
    slug: str,
    connection: psycopg.Connection | None = None,
) -> Collection | None:
    sql = """
        SELECT id, slug, name, is_default, created_at, updated_at
        FROM collections
        WHERE slug = %s
    """
    if connection is not None:
        with connection.cursor(row_factory=dict_row) as cursor:
            cursor.execute(sql, (slug,))
            row = cursor.fetchone()
    else:
        with pooled_connection() as owned:
            with owned.cursor(row_factory=dict_row) as cursor:
                cursor.execute(sql, (slug,))
                row = cursor.fetchone()
    if row is None:
        return None
    return Collection(
        id=row["id"],
        slug=row["slug"],
        name=row["name"],
        is_default=row["is_default"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _ready_document_matching_checksum(
    collection_id: UUID,
    filename: str,
    checksum: str,
    connection: psycopg.Connection | None = None,
) -> dict[str, object] | None:
    matches = [
        document
        for document in list_documents(collection_id, connection=connection)
        if document.filename == filename
        and document.status == "ready"
        and document.checksum_sha256 == checksum
    ]
    if not matches:
        return None
    chosen = matches[0]
    return {
        "id": chosen.id,
        "status": chosen.status,
        "checksum_sha256": chosen.checksum_sha256,
        "storage_path": chosen.storage_path,
    }


def _retire_superseded_ready_documents(
    collection: Collection,
    *,
    filename: str,
    keep_id: UUID,
    storage: FileStorage,
    connection: psycopg.Connection | None,
) -> int:
    retired = 0
    for document in list_documents(collection.id, connection=connection):
        if document.filename != filename:
            continue
        if document.status != "ready" or document.id == keep_id:
            continue
        _delete_evaluation_document(
            collection,
            document.id,
            document.storage_path,
            storage=storage,
            connection=connection,
        )
        retired += 1
    return retired


def _document_by_filename(
    collection_id: UUID,
    filename: str,
    connection: psycopg.Connection | None = None,
) -> dict[str, object] | None:
    matches = [
        document
        for document in list_documents(collection_id, connection=connection)
        if document.filename == filename
    ]
    if not matches:
        return None
    ready = [item for item in matches if item.status == "ready"]
    chosen = ready[0] if ready else matches[0]
    return {
        "id": chosen.id,
        "status": chosen.status,
        "checksum_sha256": chosen.checksum_sha256,
        "storage_path": chosen.storage_path,
    }


def _retire_incomplete_replacement_attempts(
    collection: Collection,
    *,
    filename: str,
    checksum: str,
    current_id: object,
    storage: FileStorage,
    connection: psycopg.Connection | None,
) -> None:
    for document in list_documents(collection.id, connection=connection):
        if current_id is not None and document.id == current_id:
            continue
        if document.filename != filename:
            continue
        if document.checksum_sha256 != checksum:
            continue
        if document.status not in {"failed", "pending"}:
            continue
        _delete_evaluation_document(
            collection,
            document.id,
            document.storage_path,
            storage=storage,
            connection=connection,
        )


def _delete_evaluation_document(
    collection: Collection,
    document_id: UUID,
    storage_path: object,
    *,
    storage: FileStorage,
    connection: psycopg.Connection | None,
) -> None:
    del connection
    if collection.is_default or collection.slug != EVAL_COLLECTION_SLUG:
        raise CorpusError(
            "Refusing to delete documents outside the evaluation collection"
        )
    path = storage_path if isinstance(storage_path, str) and storage_path else None
    marker_id = None
    if path is not None:
        marker_id = _record_storage_orphan(collection.id, document_id, path)
    try:
        # delete_document() without a caller connection opens its own
        # transaction and commits on success. A caller-supplied connection is
        # not used here because _write_connection() would yield it as-is and
        # leave commit or rollback to the caller. The file is deleted only
        # after this committed deletion returns.
        delete_document(collection.id, document_id)
    except Exception:
        if marker_id is not None and _document_exists(collection.id, document_id):
            _delete_orphan_marker(collection.id, marker_id)
        raise
    if path is None:
        return
    try:
        storage.delete(path)
    except StorageNotFoundError:
        if marker_id is not None:
            _delete_orphan_marker(collection.id, marker_id)
        return
    except StorageError as exc:
        raise CorpusCleanupError(
            collection_id=collection.id,
            document_id=document_id,
            storage_path=path,
        ) from exc
    if marker_id is not None:
        _delete_orphan_marker(collection.id, marker_id)


def _record_storage_orphan(
    collection_id: UUID,
    document_id: UUID,
    storage_path: str,
) -> UUID:
    payload = {
        "kind": ORPHAN_RECORD_KIND,
        "collection_id": str(collection_id),
        "document_id": str(document_id),
        "storage_path": storage_path,
    }
    marker = create_document(
        collection_id,
        f"{ORPHAN_MARKER_PREFIX}{document_id}",
        status="failed",
        error_message=json.dumps(payload, sort_keys=True),
        checksum_sha256=None,
        storage_path=None,
    )
    return marker.id


def _delete_orphan_marker(collection_id: UUID, marker_id: UUID) -> None:
    try:
        delete_document(collection_id, marker_id)
    except NotFoundError:
        return


def _document_exists(collection_id: UUID, document_id: UUID) -> bool:
    try:
        get_document(collection_id, document_id)
    except NotFoundError:
        return False
    return True


def _is_orphan_marker(filename: str) -> bool:
    return filename.startswith(ORPHAN_MARKER_PREFIX)


def _orphan_payload(error_message: str | None) -> dict[str, str] | None:
    if not error_message:
        return None
    try:
        payload = json.loads(error_message)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict) or payload.get("kind") != ORPHAN_RECORD_KIND:
        return None
    collection_id = payload.get("collection_id")
    document_id = payload.get("document_id")
    storage_path = payload.get("storage_path")
    if not (
        isinstance(collection_id, str)
        and isinstance(document_id, str)
        and isinstance(storage_path, str)
        and storage_path
    ):
        return None
    return {
        "collection_id": collection_id,
        "document_id": document_id,
        "storage_path": storage_path,
    }
