from __future__ import annotations

from uuid import UUID

import pytest
from app.evaluation.errors import LocatorError
from app.evaluation.locators import (
    MatchableChunk,
    locator_matches_chunk,
    normalize_text,
    require_unique_resolution,
    resolve_locator,
)
from app.evaluation.schemas import GoldLocator

CHUNK_A = UUID("00000000-0000-0000-0000-00000000000a")
CHUNK_B = UUID("00000000-0000-0000-0000-00000000000b")


def _chunk(**overrides: object) -> MatchableChunk:
    values = {
        "chunk_id": CHUNK_A,
        "filename": "nimbus-authentication.md",
        "content": "Access tokens expire after 900 seconds.",
        "heading_path": "Authentication > Access tokens",
        "page_number": None,
        "section_kind": "heading",
        "openapi_method": None,
        "openapi_path": None,
        "openapi_operation_id": None,
    }
    values.update(overrides)
    return MatchableChunk(**values)  # type: ignore[arg-type]


def test_normalize_text_collapses_case_and_whitespace() -> None:
    assert normalize_text("  Access   TOKENS\nexpire ") == "access tokens expire"


def test_filename_plus_excerpt_matches_uniquely() -> None:
    locator = GoldLocator(
        filename="nimbus-authentication.md",
        excerpt="Access tokens expire after 900 seconds.",
    )
    assert locator_matches_chunk(locator, _chunk())
    resolution = resolve_locator(locator, [_chunk()])
    assert require_unique_resolution(resolution).chunk_id == CHUNK_A


def test_filename_alone_never_matches_even_if_constructed() -> None:
    locator = GoldLocator.model_construct(filename="nimbus-authentication.md")
    assert locator_matches_chunk(locator, _chunk()) is False


def test_zero_matches_fail_closed() -> None:
    locator = GoldLocator(
        filename="nimbus-authentication.md",
        excerpt="does not exist",
    )
    resolution = resolve_locator(locator, [_chunk()])
    assert resolution.match_count == 0
    with pytest.raises(LocatorError, match="no chunks"):
        require_unique_resolution(resolution)


def test_multiple_matches_fail_closed() -> None:
    locator = GoldLocator(
        filename="nimbus-authentication.md",
        heading_path="Authentication > Access tokens",
    )
    chunks = [_chunk(), _chunk(chunk_id=CHUNK_B)]
    resolution = resolve_locator(locator, chunks)
    assert resolution.match_count == 2
    with pytest.raises(LocatorError, match="2 chunks"):
        require_unique_resolution(resolution)
