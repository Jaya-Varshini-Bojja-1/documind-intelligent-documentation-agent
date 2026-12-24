"""Synchronous document ingestion lifecycle and persistence."""

from __future__ import annotations

import hashlib
import logging
from uuid import UUID

from app.db import transaction
from app.ingest.chunk import chunk_extraction
from app.ingest.embeddings import (
    EmbeddingConfigError,
    EmbeddingError,
    EmbeddingsClient,
)
from app.ingest.errors import IngestError
from app.ingest.extract import extract_document
from app.ingest.models import DocumentChunk, IngestLimits, ValidatedUpload
from app.ingest.recovery import recover_inactive_ingestions
from app.ingest.registry import ACTIVE_INGESTIONS
from app.ingest.validate import validate_upload
from app.repositories import (
    ChunkInsert,
    ConflictError,
    Document,
    PersistenceError,
    create_document,
    delete_chunks,
    get_collection,
    get_default_collection,
    get_document,
    get_document_by_checksum,
    insert_chunks,
    touch_ingestion_heartbeat,
    update_document,
)
from app.storage import FileStorage, StorageError

logger = logging.getLogger(__name__)

DUPLICATE_CHECKSUM_MESSAGE = "A pending or ready document with this checksum exists"


def ingest_upload(
    filename: str,
    content: bytes,
    content_type: str | None = None,
    *,
    collection_id: UUID | None = None,
    storage: FileStorage | None = None,
    embeddings: EmbeddingsClient | None = None,
    limits: IngestLimits | None = None,
) -> Document:
    """Validate, store, extract, chunk, embed, and persist one upload."""
    recover_inactive_ingestions()
    resolved_limits = limits if limits is not None else IngestLimits.from_settings()
    upload = validate_upload(filename, content, content_type, resolved_limits)
    resolved_storage = storage if storage is not None else FileStorage()
    resolved_embeddings = (
        embeddings if embeddings is not None else EmbeddingsClient.from_settings()
    )
    resolved_collection_id = _resolve_collection_id(collection_id)

    checksum = hashlib.sha256(upload.content).hexdigest()
    existing = get_document_by_checksum(resolved_collection_id, checksum)
    if existing is not None:
        raise ConflictError(DUPLICATE_CHECKSUM_MESSAGE)

    with ACTIVE_INGESTIONS.locked():
        try:
            document = create_document(
                resolved_collection_id,
                upload.filename,
                content_type=upload.content_type,
                byte_size=upload.byte_size,
                checksum_sha256=checksum,
                status="pending",
            )
        except ConflictError:
            raise ConflictError(DUPLICATE_CHECKSUM_MESSAGE) from None
        ACTIVE_INGESTIONS.add(document.id)

    try:
        return _run_ingestion(
            document,
            upload,
            storage=resolved_storage,
            embeddings=resolved_embeddings,
            limits=resolved_limits,
        )
    except Exception as exc:
        try:
            _fail_ingestion(document, exc)
        except Exception as cleanup_exc:
            raise cleanup_exc from exc
        raise
    finally:
        ACTIVE_INGESTIONS.discard(document.id)


def _resolve_collection_id(collection_id: UUID | None) -> UUID:
    if collection_id is None:
        return get_default_collection().id
    return get_collection(collection_id).id


def _run_ingestion(
    document: Document,
    upload: ValidatedUpload,
    *,
    storage: FileStorage,
    embeddings: EmbeddingsClient,
    limits: IngestLimits,
) -> Document:
    _heartbeat(document)
    storage_path = storage.store(
        document.collection_id,
        document.id,
        upload.filename,
        upload.content,
    )
    document = update_document(
        document.collection_id,
        document.id,
        storage_path=storage_path,
    )
    _heartbeat(document)

    extracted = extract_document(upload, limits)
    _heartbeat(document)

    chunks = chunk_extraction(extracted)
    if not chunks:
        raise IngestError("Document produced no chunks")
    _heartbeat(document)

    vectors = embeddings.embed_texts([chunk.content for chunk in chunks])
    if len(vectors) != len(chunks):
        raise EmbeddingError("Embedding count does not match chunk count")
    _heartbeat(document)

    _persist_ready_document(document, extracted.text, chunks, vectors)
    ready = get_document(document.collection_id, document.id)
    logger.info(
        "Document ingestion completed",
        extra={
            "collection_id": str(document.collection_id),
            "document_id": str(document.id),
            "chunk_count": len(chunks),
        },
    )
    return ready


def _persist_ready_document(
    document: Document,
    extracted_text: str,
    chunks: tuple[DocumentChunk, ...],
    vectors: tuple[tuple[float, ...], ...],
) -> None:
    inserts = [
        ChunkInsert(
            ordinal=chunk.ordinal,
            content=chunk.content,
            embedding=vector,
            heading_path=chunk.heading_path,
            page_number=chunk.page_number,
            section_kind=chunk.section_kind,
            openapi_method=chunk.openapi_method,
            openapi_path=chunk.openapi_path,
            openapi_operation_id=chunk.openapi_operation_id,
        )
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]
    with transaction() as connection:
        insert_chunks(
            document.collection_id,
            document.id,
            inserts,
            connection=connection,
        )
        update_document(
            document.collection_id,
            document.id,
            status="ready",
            extracted_text=extracted_text,
            clear_error_message=True,
            connection=connection,
        )
        touch_ingestion_heartbeat(
            document.collection_id,
            document.id,
            connection=connection,
        )


def _fail_ingestion(document: Document, exc: Exception) -> None:
    try:
        with transaction() as connection:
            delete_chunks(
                document.collection_id,
                document.id,
                connection=connection,
            )
            update_document(
                document.collection_id,
                document.id,
                status="failed",
                error_message=_public_error_message(exc),
                connection=connection,
            )
    except Exception:
        logger.exception(
            "Failed to clean up after ingestion error",
            extra={
                "collection_id": str(document.collection_id),
                "document_id": str(document.id),
            },
        )
        raise
    logger.warning(
        "Document ingestion failed",
        extra={
            "collection_id": str(document.collection_id),
            "document_id": str(document.id),
            "error_type": type(exc).__name__,
        },
    )


def _heartbeat(document: Document) -> None:
    touch_ingestion_heartbeat(document.collection_id, document.id)


def _public_error_message(exc: Exception) -> str:
    if isinstance(exc, EmbeddingConfigError):
        return str(exc)
    if isinstance(exc, EmbeddingError):
        return "Embedding generation failed"
    if isinstance(exc, IngestError):
        message = str(exc).strip()
        return message or "Document ingestion failed"
    if isinstance(exc, StorageError):
        return "Failed to store the original document"
    if isinstance(exc, PersistenceError):
        return "Failed to persist the ingested document"
    return "Document ingestion failed"
