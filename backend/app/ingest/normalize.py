"""Deterministic text normalization for extracted documents."""

from __future__ import annotations

import re

from app.ingest.errors import EmptyDocumentError, InvalidDocumentError

_FENCE_RE = re.compile(r"^(```|~~~)")


def decode_utf8(content: bytes) -> str:
    """Decode UTF-8 bytes and strip a leading BOM."""
    if b"\x00" in content:
        raise InvalidDocumentError("Document contains binary content")
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InvalidDocumentError("Document is not valid UTF-8") from exc
    if text.startswith("\ufeff"):
        text = text[1:]
    return text


def normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def collapse_blank_lines(text: str, *, preserve_fences: bool = False) -> str:
    """Collapse runs of 3+ blank lines to 2, optionally preserving fenced code."""
    lines = text.split("\n")
    output: list[str] = []
    blank_run = 0
    in_fence = False
    fence_marker = ""

    for line in lines:
        if preserve_fences:
            stripped = line.lstrip()
            match = _FENCE_RE.match(stripped)
            if match:
                marker = match.group(1)
                if not in_fence:
                    in_fence = True
                    fence_marker = marker
                elif stripped.startswith(fence_marker):
                    in_fence = False
                    fence_marker = ""
                blank_run = 0
                output.append(line)
                continue
            if in_fence:
                output.append(line)
                continue

        if line.strip() == "":
            blank_run += 1
            if blank_run <= 2:
                output.append("")
            continue
        blank_run = 0
        output.append(line)
    return "\n".join(output)


def normalize_text(text: str, *, preserve_fences: bool = False) -> str:
    """Normalize newlines and blank lines without changing technical content."""
    if text.startswith("\ufeff"):
        text = text[1:]
    normalized = collapse_blank_lines(
        normalize_newlines(text),
        preserve_fences=preserve_fences,
    )
    return normalized.strip("\n")


def require_normalized_text(text: str, *, preserve_fences: bool = False) -> str:
    normalized = normalize_text(text, preserve_fences=preserve_fences)
    if not normalized.strip():
        raise EmptyDocumentError("Document has no extractable text")
    return normalized
