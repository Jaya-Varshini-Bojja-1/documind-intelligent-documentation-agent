"""Deterministic gold-locator normalization and unique chunk matching."""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID

from app.evaluation.errors import LocatorError
from app.evaluation.schemas import ADDITIONAL_LOCATOR_FIELDS, GoldLocator


@dataclass(frozen=True)
class MatchableChunk:
    chunk_id: UUID
    filename: str
    content: str
    heading_path: str | None
    page_number: int | None
    section_kind: str | None
    openapi_method: str | None
    openapi_path: str | None
    openapi_operation_id: str | None


@dataclass(frozen=True)
class LocatorResolution:
    locator: GoldLocator
    matches: tuple[MatchableChunk, ...]

    @property
    def match_count(self) -> int:
        return len(self.matches)

    @property
    def chunk_id(self) -> UUID | None:
        if len(self.matches) != 1:
            return None
        return self.matches[0].chunk_id


def normalize_text(value: str) -> str:
    collapsed = " ".join(unicodedata.normalize("NFKC", value).casefold().split())
    return collapsed.strip()


def locator_matches_chunk(locator: GoldLocator, chunk: MatchableChunk) -> bool:
    if chunk.filename != locator.filename:
        return False
    if not _has_additional_field(locator):
        return False
    if locator.heading_path is not None and chunk.heading_path != locator.heading_path:
        return False
    if locator.page_number is not None and chunk.page_number != locator.page_number:
        return False
    if locator.section_kind is not None and chunk.section_kind != locator.section_kind:
        return False
    if (
        locator.openapi_method is not None
        and (chunk.openapi_method or "").lower() != locator.openapi_method.lower()
    ):
        return False
    if locator.openapi_path is not None and chunk.openapi_path != locator.openapi_path:
        return False
    if (
        locator.openapi_operation_id is not None
        and chunk.openapi_operation_id != locator.openapi_operation_id
    ):
        return False
    if locator.excerpt:
        needle = normalize_text(locator.excerpt)
        haystack = normalize_text(chunk.content)
        if not needle or needle not in haystack:
            return False
    return True


def resolve_locator(
    locator: GoldLocator, chunks: Sequence[MatchableChunk]
) -> LocatorResolution:
    matches = tuple(chunk for chunk in chunks if locator_matches_chunk(locator, chunk))
    return LocatorResolution(locator=locator, matches=matches)


def require_unique_resolution(resolution: LocatorResolution) -> MatchableChunk:
    if resolution.match_count == 0:
        raise LocatorError(
            f"Gold locator for {resolution.locator.filename} matched no chunks"
        )
    if resolution.match_count > 1:
        raise LocatorError(
            f"Gold locator for {resolution.locator.filename} matched "
            f"{resolution.match_count} chunks"
        )
    return resolution.matches[0]


def _has_additional_field(locator: GoldLocator) -> bool:
    return any(
        getattr(locator, name) not in (None, "") for name in ADDITIONAL_LOCATOR_FIELDS
    )
