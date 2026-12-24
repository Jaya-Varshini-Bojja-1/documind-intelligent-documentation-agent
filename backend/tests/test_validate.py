from __future__ import annotations

import pytest
from app.ingest.errors import (
    EmptyDocumentError,
    InvalidDocumentError,
    PayloadTooLargeError,
    UnsupportedFormatError,
)
from app.ingest.models import IngestLimits
from app.ingest.validate import validate_upload

LIMITS = IngestLimits(
    max_upload_bytes=1024,
    max_pdf_pages=200,
    max_extracted_characters=1_000_000,
    yaml_max_aliases=50,
    yaml_max_depth=40,
    yaml_max_nodes=20_000,
    yaml_max_expanded_visits=50_000,
)


@pytest.mark.parametrize(
    ("filename", "content", "content_type", "source_type"),
    [
        ("guide.md", b"# Title\n", "text/markdown", "markdown"),
        ("notes.txt", b"hello", "text/plain; charset=utf-8", "text"),
        ("spec.pdf", b"%PDF-1.4\n%", "application/pdf", "pdf"),
        ("api.yaml", b"openapi: 3.0.3\n", "application/yaml", "openapi"),
        ("api.yml", b"openapi: 3.0.3\n", "text/yaml", "openapi"),
        ("api.json", b'{"openapi":"3.0.3"}', "application/json", "openapi"),
        ("guide.md", b"# Title\n", "application/octet-stream", "markdown"),
    ],
)
def test_validate_accepts_supported_uploads(
    filename: str, content: bytes, content_type: str, source_type: str
) -> None:
    upload = validate_upload(filename, content, content_type, LIMITS)
    assert upload.filename == filename
    assert upload.source_type == source_type
    assert upload.byte_size == len(content)


def test_validate_rejects_unsupported_extension() -> None:
    with pytest.raises(UnsupportedFormatError, match="extension"):
        validate_upload("payload.exe", b"MZ", "application/octet-stream", LIMITS)


def test_validate_rejects_empty_document() -> None:
    with pytest.raises(EmptyDocumentError):
        validate_upload("notes.txt", b"", "text/plain", LIMITS)


def test_validate_rejects_oversize_document() -> None:
    with pytest.raises(PayloadTooLargeError):
        validate_upload("notes.txt", b"x" * 1025, "text/plain", LIMITS)


def test_validate_rejects_content_type_mismatch() -> None:
    with pytest.raises(UnsupportedFormatError, match="Content type"):
        validate_upload("notes.txt", b"hello", "application/pdf", LIMITS)


def test_validate_rejects_pdf_magic_mismatch() -> None:
    with pytest.raises(UnsupportedFormatError, match="%PDF-"):
        validate_upload("spec.pdf", b"not a pdf", "application/pdf", LIMITS)
    with pytest.raises(UnsupportedFormatError, match="does not match"):
        validate_upload("notes.txt", b"%PDF-1.4\n", "text/plain", LIMITS)


def test_validate_rejects_json_and_yaml_sniff_mismatch() -> None:
    with pytest.raises(UnsupportedFormatError, match="JSON"):
        validate_upload("api.json", b"openapi: 3.0.3\n", "application/json", LIMITS)
    with pytest.raises(UnsupportedFormatError, match="YAML"):
        validate_upload("api.yaml", b'{"openapi":"3.0.3"}', "application/yaml", LIMITS)


def test_validate_rejects_invalid_utf8_text() -> None:
    with pytest.raises(InvalidDocumentError, match="UTF-8"):
        validate_upload("notes.txt", b"\xff\xfe", "text/plain", LIMITS)


def test_validate_rejects_invalid_filename() -> None:
    with pytest.raises(InvalidDocumentError, match="filename"):
        validate_upload("..", b"hello", "text/plain", LIMITS)
