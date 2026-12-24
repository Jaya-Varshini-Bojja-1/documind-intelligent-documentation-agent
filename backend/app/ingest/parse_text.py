"""Plain-text extraction."""

from __future__ import annotations

from app.ingest.models import ExtractedSection
from app.ingest.normalize import decode_utf8, require_normalized_text


def parse_text(content: bytes) -> tuple[str, tuple[ExtractedSection, ...]]:
    text = require_normalized_text(decode_utf8(content))
    section = ExtractedSection(text=text, section_kind="body")
    return text, (section,)
