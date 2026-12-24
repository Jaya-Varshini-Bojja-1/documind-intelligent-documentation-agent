"""Upload validation for supported documentation formats."""

from __future__ import annotations

from pathlib import Path

from app.ingest.errors import (
    EmptyDocumentError,
    InvalidDocumentError,
    PayloadTooLargeError,
    UnsupportedFormatError,
)
from app.ingest.models import IngestLimits, ValidatedUpload
from app.ingest.normalize import decode_utf8

ALLOWED_EXTENSIONS = {
    ".md": "markdown",
    ".txt": "text",
    ".pdf": "pdf",
    ".yaml": "openapi",
    ".yml": "openapi",
    ".json": "openapi",
}

CANONICAL_CONTENT_TYPES = {
    ".md": "text/markdown",
    ".txt": "text/plain",
    ".pdf": "application/pdf",
    ".yaml": "application/yaml",
    ".yml": "application/yaml",
    ".json": "application/json",
}

ALLOWED_CONTENT_TYPES = {
    ".md": {"text/markdown", "text/x-markdown", "text/plain"},
    ".txt": {"text/plain"},
    ".pdf": {"application/pdf"},
    ".yaml": {
        "application/yaml",
        "application/x-yaml",
        "text/yaml",
        "text/x-yaml",
        "application/openapi+yaml",
    },
    ".yml": {
        "application/yaml",
        "application/x-yaml",
        "text/yaml",
        "text/x-yaml",
        "application/openapi+yaml",
    },
    ".json": {"application/json", "application/openapi+json", "text/json"},
}

OCTET_STREAM = "application/octet-stream"


def validate_upload(
    filename: str,
    content: bytes,
    content_type: str | None = None,
    limits: IngestLimits | None = None,
) -> ValidatedUpload:
    """Validate filename, declared type, size, and content sniff."""
    resolved_limits = limits if limits is not None else IngestLimits.from_settings()
    safe_name = _safe_filename(filename)
    extension = Path(safe_name).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise UnsupportedFormatError("Unsupported file extension")
    if not content:
        raise EmptyDocumentError("Document is empty")
    if len(content) > resolved_limits.max_upload_bytes:
        raise PayloadTooLargeError("Document exceeds the maximum upload size")

    declared = _normalize_content_type(content_type)
    _validate_declared_type(extension, declared)
    _validate_content_sniff(extension, content)
    return ValidatedUpload(
        filename=safe_name,
        extension=extension,
        content_type=declared or CANONICAL_CONTENT_TYPES[extension],
        source_type=ALLOWED_EXTENSIONS[extension],
        content=content,
        byte_size=len(content),
    )


def _safe_filename(filename: str) -> str:
    if not isinstance(filename, str) or "\x00" in filename:
        raise InvalidDocumentError("Invalid original filename")
    name = Path(filename.replace("\\", "/")).name.strip()
    if name in {"", ".", ".."}:
        raise InvalidDocumentError("Invalid original filename")
    if len(name) > 255:
        raise InvalidDocumentError("Original filename is too long")
    return name


def _normalize_content_type(content_type: str | None) -> str | None:
    if content_type is None:
        return None
    normalized = content_type.split(";", 1)[0].strip().lower()
    return normalized or None


def _validate_declared_type(extension: str, content_type: str | None) -> None:
    if content_type is None or content_type == OCTET_STREAM:
        return
    if content_type not in ALLOWED_CONTENT_TYPES[extension]:
        raise UnsupportedFormatError("Content type does not match the file extension")


def _validate_content_sniff(extension: str, content: bytes) -> None:
    if extension == ".pdf":
        if not content.startswith(b"%PDF-"):
            raise UnsupportedFormatError("PDF content is missing the %PDF- header")
        return

    if content.startswith(b"%PDF-"):
        raise UnsupportedFormatError("File content does not match the extension")

    text = decode_utf8(content)
    stripped = text.lstrip()
    if extension == ".json":
        if not stripped.startswith(("{", "[")):
            raise UnsupportedFormatError("JSON content does not match the extension")
        return
    if extension in {".yaml", ".yml"} and stripped.startswith(("{", "[")):
        raise UnsupportedFormatError("YAML content does not match the extension")
    if extension in {".md", ".txt"} and stripped.startswith(("{", "[")):
        # Plain-text formats may legally start with braces; only reject PDF magic.
        return
