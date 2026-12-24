"""Validate, extract, and normalize uploaded documents."""

from __future__ import annotations

from app.ingest.errors import EmptyDocumentError, InvalidDocumentError
from app.ingest.models import ExtractionResult, IngestLimits, ValidatedUpload
from app.ingest.normalize import normalize_text
from app.ingest.parse_markdown import parse_markdown
from app.ingest.parse_openapi import parse_openapi
from app.ingest.parse_pdf import parse_pdf
from app.ingest.parse_text import parse_text
from app.ingest.validate import validate_upload


def extract_document(
    upload: ValidatedUpload,
    limits: IngestLimits | None = None,
) -> ExtractionResult:
    """Extract and normalize a previously validated upload."""
    resolved_limits = limits if limits is not None else IngestLimits.from_settings()
    openapi_version = None

    if upload.source_type == "markdown":
        text, sections = parse_markdown(upload.content)
    elif upload.source_type == "text":
        text, sections = parse_text(upload.content)
    elif upload.source_type == "pdf":
        text, sections = parse_pdf(upload.content, resolved_limits)
    elif upload.source_type == "openapi":
        text, sections, openapi_version = parse_openapi(
            upload.content,
            upload.extension,
            resolved_limits,
        )
    else:
        raise InvalidDocumentError("Unsupported document type")

    preserve_fences = upload.source_type in {"markdown", "openapi"}
    normalized = normalize_text(text, preserve_fences=preserve_fences)
    if not normalized.strip():
        raise EmptyDocumentError("Document has no extractable text")
    if len(normalized) > resolved_limits.max_extracted_characters:
        raise InvalidDocumentError("Extracted character count exceeded")
    return ExtractionResult(
        text=normalized,
        sections=sections,
        source_type=upload.source_type,
        openapi_version=openapi_version,
    )


def preprocess_upload(
    filename: str,
    content: bytes,
    content_type: str | None = None,
    limits: IngestLimits | None = None,
) -> ExtractionResult:
    """Validate an upload, then extract and normalize its text."""
    resolved_limits = limits if limits is not None else IngestLimits.from_settings()
    upload = validate_upload(filename, content, content_type, resolved_limits)
    return extract_document(upload, resolved_limits)
