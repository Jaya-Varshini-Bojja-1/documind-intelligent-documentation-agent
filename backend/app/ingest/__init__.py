"""Document ingestion preprocessing."""

from app.ingest.chunk import chunk_extraction, chunk_sections, count_tokens
from app.ingest.embeddings import (
    EmbeddingConfigError,
    EmbeddingError,
    EmbeddingInputError,
    EmbeddingProviderError,
    EmbeddingResponseError,
    EmbeddingsClient,
)
from app.ingest.errors import (
    EmptyDocumentError,
    IngestError,
    InvalidDocumentError,
    PayloadTooLargeError,
    UnsupportedFormatError,
)
from app.ingest.extract import extract_document, preprocess_upload
from app.ingest.models import (
    DocumentChunk,
    ExtractedSection,
    ExtractionResult,
    IngestLimits,
    ValidatedUpload,
)
from app.ingest.pipeline import ingest_upload
from app.ingest.recovery import (
    INTERRUPTED_ERROR_MESSAGE,
    recover_inactive_ingestions,
    recover_startup_ingestions,
)
from app.ingest.registry import ACTIVE_INGESTIONS, ActiveIngestionRegistry
from app.ingest.validate import validate_upload

__all__ = [
    "ACTIVE_INGESTIONS",
    "ActiveIngestionRegistry",
    "DocumentChunk",
    "EmbeddingConfigError",
    "EmbeddingError",
    "EmbeddingInputError",
    "EmbeddingProviderError",
    "EmbeddingResponseError",
    "EmbeddingsClient",
    "EmptyDocumentError",
    "ExtractedSection",
    "ExtractionResult",
    "INTERRUPTED_ERROR_MESSAGE",
    "IngestError",
    "IngestLimits",
    "InvalidDocumentError",
    "PayloadTooLargeError",
    "UnsupportedFormatError",
    "ValidatedUpload",
    "chunk_extraction",
    "chunk_sections",
    "count_tokens",
    "extract_document",
    "ingest_upload",
    "preprocess_upload",
    "recover_inactive_ingestions",
    "recover_startup_ingestions",
    "validate_upload",
]
