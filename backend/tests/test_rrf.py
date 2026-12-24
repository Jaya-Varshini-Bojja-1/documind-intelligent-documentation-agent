from uuid import UUID

import pytest
from app.retrieval.rrf import RRF_K, fuse_ranked_lists

ID_A = UUID("00000000-0000-0000-0000-00000000000a")
ID_B = UUID("00000000-0000-0000-0000-00000000000b")
ID_C = UUID("00000000-0000-0000-0000-00000000000c")


def test_rrf_k_is_sixty() -> None:
    assert RRF_K == 60


def test_rrf_scores_single_list_with_one_based_ranks() -> None:
    fused = fuse_ranked_lists([ID_A, ID_B])
    assert fused == [
        (ID_A, 1.0 / (60 + 1)),
        (ID_B, 1.0 / (60 + 2)),
    ]


def test_rrf_adds_scores_for_overlapping_hits() -> None:
    fused = fuse_ranked_lists([ID_A, ID_B], [ID_B, ID_C])
    scores = dict(fused)
    assert scores[ID_B] == pytest.approx(1.0 / (60 + 2) + 1.0 / (60 + 1))
    assert scores[ID_A] == pytest.approx(1.0 / (60 + 1))
    assert scores[ID_C] == pytest.approx(1.0 / (60 + 2))
    assert [chunk_id for chunk_id, _score in fused] == [ID_B, ID_A, ID_C]


def test_rrf_keeps_single_list_hits() -> None:
    fused = fuse_ranked_lists([ID_A], [ID_B])
    assert {chunk_id for chunk_id, _score in fused} == {ID_A, ID_B}


def test_rrf_deduplicates_ids_within_one_list() -> None:
    fused = fuse_ranked_lists([ID_A, ID_A, ID_B])
    assert fused == [
        (ID_A, 1.0 / (60 + 1)),
        (ID_B, 1.0 / (60 + 2)),
    ]


def test_rrf_breaks_score_ties_by_chunk_id() -> None:
    fused = fuse_ranked_lists([ID_B], [ID_A])
    assert [chunk_id for chunk_id, _score in fused] == [ID_A, ID_B]
    assert fused[0][1] == fused[1][1]


def test_rrf_truncates_to_limit() -> None:
    fused = fuse_ranked_lists([ID_A, ID_B, ID_C], limit=2)
    assert [chunk_id for chunk_id, _score in fused] == [ID_A, ID_B]


def test_rrf_rejects_invalid_k_or_limit() -> None:
    with pytest.raises(ValueError, match="k"):
        fuse_ranked_lists([ID_A], k=0)
    with pytest.raises(ValueError, match="limit"):
        fuse_ranked_lists([ID_A], limit=0)
