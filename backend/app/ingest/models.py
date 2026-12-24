"""Shared ingestion preprocessing models."""

from __future__ import annotations

from dataclasses import dataclass

from app.config import Settings, get_settings


@dataclass(frozen=True)
class IngestLimits:
    """Resource bounds used by validation, parsing, and extraction."""

    max_upload_bytes: int
    max_pdf_pages: int
    max_extracted_characters: int
    yaml_max_aliases: int
    yaml_max_depth: int
    yaml_max_nodes: int
    yaml_max_expanded_visits: int

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> IngestLimits:
        resolved = settings if settings is not None else get_settings()
        return cls(
            max_upload_bytes=resolved.max_upload_bytes,
            max_pdf_pages=resolved.max_pdf_pages,
            max_extracted_characters=resolved.max_extracted_characters,
            yaml_max_aliases=resolved.yaml_max_aliases,
            yaml_max_depth=resolved.yaml_max_depth,
            yaml_max_nodes=resolved.yaml_max_nodes,
            yaml_max_expanded_visits=resolved.yaml_max_expanded_visits,
        )


@dataclass(frozen=True)
class ValidatedUpload:
    """An upload that passed extension, type, size, and content sniff checks."""

    filename: str
    extension: str
    content_type: str
    source_type: str
    content: bytes
    byte_size: int


@dataclass(frozen=True)
class ExtractedSection:
    """A normalized extraction unit with metadata for the later chunker."""

    text: str
    section_kind: str
    heading_path: str | None = None
    page_number: int | None = None
    openapi_method: str | None = None
    openapi_path: str | None = None
    openapi_operation_id: str | None = None


@dataclass(frozen=True)
class ExtractionResult:
    """Normalized extracted text plus structured sections."""

    text: str
    sections: tuple[ExtractedSection, ...]
    source_type: str
    openapi_version: str | None = None


@dataclass(frozen=True)
class DocumentChunk:
    """A deterministic chunk ready for embedding and later persistence."""

    ordinal: int
    content: str
    heading_path: str | None = None
    page_number: int | None = None
    section_kind: str | None = None
    openapi_method: str | None = None
    openapi_path: str | None = None
    openapi_operation_id: str | None = None
