"""Document ingestion and management HTTP routes."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, File, UploadFile
from fastapi.responses import Response

from app.api.errors import http_error
from app.api.schemas import (
    DocumentDetailResponse,
    DocumentListResponse,
    DocumentStatusResponse,
    DocumentSummaryResponse,
)
from app.ingest.errors import PayloadTooLargeError
from app.ingest.models import IngestLimits
from app.ingest.pipeline import ingest_upload
from app.repositories import (
    delete_document,
    get_collection,
    get_document,
    list_documents,
)
from app.storage import FileStorage, StorageNotFoundError

router = APIRouter()


@router.post(
    "/api/collections/{collection_id}/documents",
    response_model=DocumentDetailResponse,
    status_code=201,
)
def upload_document(
    collection_id: UUID,
    file: UploadFile = File(...),
) -> DocumentDetailResponse:
    try:
        get_collection(collection_id)
        filename = file.filename or ""
        content = _read_upload_bytes(file)
        document = ingest_upload(
            filename,
            content,
            file.content_type,
            collection_id=collection_id,
        )
    except Exception as exc:
        raise http_error(exc) from exc
    return DocumentDetailResponse.from_document(document)


@router.get(
    "/api/collections/{collection_id}/documents",
    response_model=DocumentListResponse,
)
def list_collection_documents(collection_id: UUID) -> DocumentListResponse:
    try:
        get_collection(collection_id)
        documents = list_documents(collection_id)
    except Exception as exc:
        raise http_error(exc) from exc
    return DocumentListResponse(
        documents=[
            DocumentSummaryResponse.from_document(document) for document in documents
        ]
    )


@router.get(
    "/api/collections/{collection_id}/documents/{document_id}",
    response_model=DocumentDetailResponse,
)
def read_document(collection_id: UUID, document_id: UUID) -> DocumentDetailResponse:
    try:
        document = get_document(collection_id, document_id)
    except Exception as exc:
        raise http_error(exc) from exc
    return DocumentDetailResponse.from_document(document)


@router.get(
    "/api/collections/{collection_id}/documents/{document_id}/status",
    response_model=DocumentStatusResponse,
)
def read_document_status(
    collection_id: UUID,
    document_id: UUID,
) -> DocumentStatusResponse:
    try:
        document = get_document(collection_id, document_id)
    except Exception as exc:
        raise http_error(exc) from exc
    return DocumentStatusResponse.from_document(document)


@router.delete(
    "/api/collections/{collection_id}/documents/{document_id}",
    status_code=204,
)
def remove_document(collection_id: UUID, document_id: UUID) -> Response:
    try:
        document = get_document(collection_id, document_id)
        delete_document(collection_id, document_id)
        _delete_stored_original(document.storage_path)
    except Exception as exc:
        raise http_error(exc) from exc
    return Response(status_code=204)


def _read_upload_bytes(file: UploadFile) -> bytes:
    """Read at most MAX_UPLOAD_BYTES + 1 so oversized uploads stay bounded."""
    max_upload_bytes = IngestLimits.from_settings().max_upload_bytes
    content = file.file.read(max_upload_bytes + 1)
    if len(content) > max_upload_bytes:
        raise PayloadTooLargeError("Document exceeds the maximum upload size")
    return content


def _delete_stored_original(storage_path: str | None) -> None:
    if not storage_path:
        return
    try:
        FileStorage().delete(storage_path)
    except StorageNotFoundError:
        return
