"""Safe HTTP error mapping for collection, document, and Ask routes."""

from __future__ import annotations

from fastapi import HTTPException

from app.agent.errors import AskConfigError, AskExecutionError, AskQueryError
from app.ingest.embeddings import EmbeddingConfigError, EmbeddingError
from app.ingest.errors import (
    EmptyDocumentError,
    IngestError,
    InvalidDocumentError,
    PayloadTooLargeError,
    UnsupportedFormatError,
)
from app.llm.errors import LLMConfigError, LLMError
from app.repositories import (
    ConflictError,
    DefaultCollectionError,
    NotFoundError,
    PersistenceError,
)
from app.retrieval.errors import RetrievalConfigError, RetrievalQueryError
from app.storage import StorageError, StorageNotFoundError, StoragePathError


def http_error(
    exc: Exception,
    *,
    fallback: str = "Document operation failed",
) -> HTTPException:
    """Map a domain error to a safe HTTP response."""
    if isinstance(exc, UnsupportedFormatError):
        return HTTPException(status_code=415, detail=_safe_detail(exc))
    if isinstance(exc, PayloadTooLargeError):
        return HTTPException(status_code=413, detail=_safe_detail(exc))
    if isinstance(exc, (EmptyDocumentError, InvalidDocumentError, IngestError)):
        return HTTPException(status_code=400, detail=_safe_detail(exc))
    if isinstance(exc, ConflictError):
        return HTTPException(status_code=409, detail=_safe_detail(exc))
    if isinstance(exc, NotFoundError):
        return HTTPException(status_code=404, detail=_safe_detail(exc))
    if isinstance(exc, DefaultCollectionError):
        return HTTPException(
            status_code=503,
            detail="Default collection is unavailable",
        )
    if isinstance(exc, EmbeddingConfigError):
        return HTTPException(status_code=503, detail=_safe_detail(exc))
    if isinstance(exc, EmbeddingError):
        return HTTPException(
            status_code=502,
            detail="Embedding generation failed",
        )
    if isinstance(exc, (StoragePathError, StorageNotFoundError, StorageError)):
        return HTTPException(
            status_code=500,
            detail="Document storage operation failed",
        )
    if isinstance(exc, PersistenceError):
        return HTTPException(
            status_code=500,
            detail="Document persistence operation failed",
        )
    if isinstance(exc, AskQueryError):
        return HTTPException(status_code=400, detail=_safe_detail(exc))
    if isinstance(exc, RetrievalQueryError):
        return HTTPException(status_code=400, detail=_safe_detail(exc))
    if isinstance(exc, (AskConfigError, LLMConfigError, RetrievalConfigError)):
        return HTTPException(status_code=503, detail=_safe_detail(exc))
    if isinstance(exc, LLMError):
        return HTTPException(status_code=502, detail="Answer generation failed")
    if isinstance(exc, AskExecutionError):
        return HTTPException(status_code=500, detail="Ask operation failed")
    return HTTPException(status_code=500, detail=fallback)


def _safe_detail(exc: Exception) -> str:
    message = str(exc).strip()
    return message or "Document operation failed"
