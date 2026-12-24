"""Deterministic token-aware chunking for extracted documents."""

from __future__ import annotations

import re
from collections.abc import Sequence
from functools import lru_cache

import tiktoken

from app.ingest.errors import InvalidDocumentError
from app.ingest.models import DocumentChunk, ExtractedSection, ExtractionResult

ENCODING_NAME = "cl100k_base"
TARGET_TOKENS = 500
OVERLAP_TOKENS = 80
MAX_TOKENS = 800

_FENCE_RE = re.compile(r"^(```|~~~)")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


@lru_cache(maxsize=1)
def get_encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding(ENCODING_NAME)


def count_tokens(text: str) -> int:
    if not text:
        return 0
    return len(get_encoding().encode(text))


def chunk_extraction(result: ExtractionResult) -> tuple[DocumentChunk, ...]:
    """Chunk an extraction result, preserving section metadata."""
    sections = result.sections
    if not sections and result.text.strip():
        sections = (ExtractedSection(text=result.text, section_kind="body"),)
    return chunk_sections(sections)


def chunk_sections(sections: Sequence[ExtractedSection]) -> tuple[DocumentChunk, ...]:
    """Chunk extracted sections independently and assign stable ordinals."""
    chunks: list[DocumentChunk] = []
    for section in sections:
        for content in _chunk_section_text(section.text):
            token_count = count_tokens(content)
            if token_count > MAX_TOKENS:
                raise InvalidDocumentError("Chunk exceeded the maximum token limit")
            chunks.append(
                DocumentChunk(
                    ordinal=len(chunks),
                    content=content,
                    heading_path=section.heading_path,
                    page_number=section.page_number,
                    section_kind=section.section_kind,
                    openapi_method=section.openapi_method,
                    openapi_path=section.openapi_path,
                    openapi_operation_id=section.openapi_operation_id,
                )
            )
    return tuple(chunks)


def _chunk_section_text(text: str) -> list[str]:
    if not text.strip():
        return []
    if count_tokens(text) <= TARGET_TOKENS:
        return [text]

    units = _section_units(text)
    packed = _pack_units(text, units)
    return _apply_overlap(text, packed)


def _section_units(text: str) -> list[tuple[int, int]]:
    units: list[tuple[int, int]] = []
    for start, end, kind in _block_spans(text):
        block = text[start:end]
        if count_tokens(block) <= MAX_TOKENS:
            units.append((start, end))
            continue
        units.extend(_split_oversized_span(text, start, end, kind))
    return _merge_undersized_units(text, units)


def _block_spans(text: str) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    lines = text.split("\n")
    offset = 0
    block_start = 0
    in_fence = False
    fence_marker = ""
    fence_start = 0

    def line_end(index: int, line: str) -> int:
        end = offset + len(line)
        if index < len(lines) - 1:
            end += 1
        return end

    for index, line in enumerate(lines):
        stripped = line.lstrip()
        fence = _FENCE_RE.match(stripped)
        current_end = line_end(index, line)
        if fence:
            marker = fence.group(1)
            if not in_fence:
                if offset > block_start:
                    spans.append((block_start, offset, "paragraph"))
                in_fence = True
                fence_marker = marker
                fence_start = offset
            elif stripped.startswith(fence_marker):
                in_fence = False
                fence_marker = ""
                spans.append((fence_start, current_end, "fence"))
                block_start = current_end
            offset = current_end
            continue
        if in_fence:
            offset = current_end
            continue
        if line.strip() == "":
            if current_end > block_start:
                spans.append((block_start, current_end, "paragraph"))
            block_start = current_end
        offset = current_end

    if in_fence and len(text) > fence_start:
        spans.append((fence_start, len(text), "fence"))
    elif len(text) > block_start:
        spans.append((block_start, len(text), "paragraph"))
    return [(start, end, kind) for start, end, kind in spans if end > start]


def _split_oversized_span(
    text: str, start: int, end: int, kind: str
) -> list[tuple[int, int]]:
    if kind == "fence":
        return _split_by_lines(text, start, end)
    sentence_spans = _split_by_sentences(text, start, end)
    units: list[tuple[int, int]] = []
    for sent_start, sent_end in sentence_spans:
        if count_tokens(text[sent_start:sent_end]) <= MAX_TOKENS:
            units.append((sent_start, sent_end))
        else:
            units.extend(_split_by_token_windows(text, sent_start, sent_end))
    return units or _split_by_token_windows(text, start, end)


def _split_by_lines(text: str, start: int, end: int) -> list[tuple[int, int]]:
    line_spans: list[tuple[int, int]] = []
    cursor = start
    while cursor < end:
        newline = text.find("\n", cursor, end)
        line_end = end if newline == -1 else newline + 1
        line_spans.append((cursor, line_end))
        cursor = line_end

    units: list[tuple[int, int]] = []
    current_start: int | None = None
    current_end = start
    for line_start, line_end in line_spans:
        line_tokens = count_tokens(text[line_start:line_end])
        if line_tokens > MAX_TOKENS:
            if current_start is not None:
                units.append((current_start, current_end))
                current_start = None
            units.extend(_split_by_token_windows(text, line_start, line_end))
            continue
        if current_start is None:
            current_start, current_end = line_start, line_end
            continue
        if count_tokens(text[current_start:line_end]) <= TARGET_TOKENS:
            current_end = line_end
            continue
        units.append((current_start, current_end))
        current_start, current_end = line_start, line_end
    if current_start is not None:
        units.append((current_start, current_end))
    return units


def _split_by_sentences(text: str, start: int, end: int) -> list[tuple[int, int]]:
    segment = text[start:end]
    spans: list[tuple[int, int]] = []
    cursor = 0
    for match in _SENTENCE_RE.finditer(segment):
        spans.append((start + cursor, start + match.end()))
        cursor = match.end()
    if cursor < len(segment):
        spans.append((start + cursor, end))
    return spans or [(start, end)]


def _split_by_token_windows(text: str, start: int, end: int) -> list[tuple[int, int]]:
    segment = text[start:end]
    tokens = get_encoding().encode(segment)
    if not tokens:
        return [(start, end)] if end > start else []

    char_offsets, complete = _token_char_offsets(segment)
    units: list[tuple[int, int]] = []
    token_start = 0
    while token_start < len(tokens):
        desired_end = min(token_start + TARGET_TOKENS, len(tokens))
        max_end = min(token_start + MAX_TOKENS, len(tokens))
        token_end = _snap_token_boundary(
            complete,
            token_start=token_start,
            desired_end=desired_end,
            max_end=max_end,
        )
        char_start = char_offsets[token_start]
        char_end = char_offsets[token_end]
        if char_end <= char_start:
            raise InvalidDocumentError("Chunk exceeded the maximum token limit")
        units.append((start + char_start, start + char_end))
        token_start = token_end
    if units and units[-1][1] < end:
        units[-1] = (units[-1][0], end)
    return units


def _token_char_offsets(segment: str) -> tuple[list[int], list[bool]]:
    """Map token boundaries onto original character offsets.

    A token may end in the middle of a UTF-8 sequence. Those boundaries are
    marked incomplete so chunk slices stay on the original code points.
    """
    encoding = get_encoding()
    tokens = encoding.encode(segment)
    char_offsets = [0]
    complete = [True]
    pending = b""
    chars = 0
    for token in tokens:
        pending += encoding.decode_single_token_bytes(token)
        try:
            decoded = pending.decode("utf-8")
        except UnicodeDecodeError:
            char_offsets.append(chars)
            complete.append(False)
            continue
        chars += len(decoded)
        pending = b""
        char_offsets.append(chars)
        complete.append(True)
    if pending or chars != len(segment):
        raise InvalidDocumentError("Chunk exceeded the maximum token limit")
    return char_offsets, complete


def _snap_token_boundary(
    complete: list[bool],
    *,
    token_start: int,
    desired_end: int,
    max_end: int,
) -> int:
    if complete[desired_end]:
        return desired_end
    snap = desired_end
    while snap > token_start and not complete[snap]:
        snap -= 1
    if snap > token_start:
        return snap
    snap = desired_end
    while snap < max_end and not complete[snap]:
        snap += 1
    if snap > token_start and complete[snap]:
        return snap
    raise InvalidDocumentError("Chunk exceeded the maximum token limit")


def _merge_undersized_units(
    text: str, units: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    if not units:
        return []
    merged = [units[0]]
    for start, end in units[1:]:
        prev_start, prev_end = merged[-1]
        combined = text[prev_start:end]
        if prev_end == start and count_tokens(combined) <= TARGET_TOKENS:
            merged[-1] = (prev_start, end)
        else:
            merged.append((start, end))
    return merged


def _pack_units(text: str, units: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not units:
        return []
    packed: list[tuple[int, int]] = []
    current_start, current_end = units[0]
    for start, end in units[1:]:
        combined_tokens = count_tokens(text[current_start:end])
        if combined_tokens <= TARGET_TOKENS:
            current_end = end
            continue
        packed.append((current_start, current_end))
        current_start, current_end = start, end
    packed.append((current_start, current_end))
    return packed


def _apply_overlap(text: str, packed: list[tuple[int, int]]) -> list[str]:
    if not packed:
        return []
    chunks = [text[packed[0][0] : packed[0][1]]]
    for index in range(1, len(packed)):
        start, end = packed[index]
        overlap_start = _overlap_start(text, packed[index - 1][0], start)
        while (
            overlap_start < start and count_tokens(text[overlap_start:end]) > MAX_TOKENS
        ):
            overlap_start = _advance_overlap(text, overlap_start, start)
        chunks.append(text[overlap_start:end])
    return chunks


def _overlap_start(text: str, previous_start: int, current_start: int) -> int:
    previous = text[previous_start:current_start]
    tokens = get_encoding().encode(previous)
    if len(tokens) <= OVERLAP_TOKENS:
        return previous_start
    char_offsets, complete = _token_char_offsets(previous)
    snap = len(tokens) - OVERLAP_TOKENS
    while snap > 0 and not complete[snap]:
        snap -= 1
    overlap_chars = len(previous) - char_offsets[snap]
    return current_start - overlap_chars


def _advance_overlap(text: str, overlap_start: int, current_start: int) -> int:
    if overlap_start >= current_start:
        return current_start
    return min(current_start, overlap_start + 1)
