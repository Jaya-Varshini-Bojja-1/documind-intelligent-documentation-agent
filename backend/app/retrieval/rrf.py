"""Pure Reciprocal Rank Fusion, deduplication, and deterministic ranking."""

from __future__ import annotations

from collections.abc import Sequence
from uuid import UUID

RRF_K = 60


def fuse_ranked_lists(
    *ranked_lists: Sequence[UUID],
    k: int = RRF_K,
    limit: int | None = None,
) -> list[tuple[UUID, float]]:
    """Fuse 1-based ranked ID lists with Reciprocal Rank Fusion.

    Duplicate IDs inside one list keep the first (best) rank. The fused
    result is unique by chunk ID and ordered by score descending, then ID.
    """
    if k < 1:
        raise ValueError("RRF k must be at least 1")
    if limit is not None and limit < 1:
        raise ValueError("RRF limit must be at least 1")

    scores: dict[UUID, float] = {}
    for ranked in ranked_lists:
        seen: set[UUID] = set()
        rank = 0
        for chunk_id in ranked:
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            rank += 1
            scores[chunk_id] = scores.get(chunk_id, 0.0) + (1.0 / (k + rank))

    fused = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    if limit is None:
        return fused
    return fused[:limit]
