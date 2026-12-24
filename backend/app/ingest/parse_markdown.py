"""Markdown extraction with heading metadata for later chunking."""

from __future__ import annotations

import re

from app.ingest.models import ExtractedSection
from app.ingest.normalize import decode_utf8, require_normalized_text

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^(```|~~~)")


def parse_markdown(content: bytes) -> tuple[str, tuple[ExtractedSection, ...]]:
    text = require_normalized_text(decode_utf8(content), preserve_fences=True)
    sections = tuple(_split_markdown_sections(text))
    if not sections:
        sections = (ExtractedSection(text=text, section_kind="body"),)
    return text, sections


def _split_markdown_sections(text: str) -> list[ExtractedSection]:
    lines = text.split("\n")
    sections: list[ExtractedSection] = []
    heading_stack: list[tuple[int, str]] = []
    current_lines: list[str] = []
    current_kind = "body"
    current_path: str | None = None
    in_fence = False
    fence_marker = ""

    def flush() -> None:
        body = "\n".join(current_lines).strip("\n")
        if body.strip():
            sections.append(
                ExtractedSection(
                    text=body,
                    section_kind=current_kind,
                    heading_path=current_path,
                )
            )

    for line in lines:
        stripped = line.lstrip()
        fence = _FENCE_RE.match(stripped)
        if fence:
            marker = fence.group(1)
            if not in_fence:
                in_fence = True
                fence_marker = marker
            elif stripped.startswith(fence_marker):
                in_fence = False
                fence_marker = ""
            current_lines.append(line)
            continue

        heading = None if in_fence else _HEADING_RE.match(line)
        if heading:
            flush()
            level = len(heading.group(1))
            title = heading.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            current_path = " > ".join(item[1] for item in heading_stack)
            current_kind = "heading"
            current_lines = [line]
            continue
        current_lines.append(line)

    flush()
    return sections
