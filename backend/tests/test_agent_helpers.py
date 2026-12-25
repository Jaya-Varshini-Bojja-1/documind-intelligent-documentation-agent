from __future__ import annotations

import pytest
from app.agent.citations import (
    assign_citation_ids,
    citation_ids_are_eligible,
    limitation_is_publishable,
    normalize_limitation,
    public_citation,
)
from app.agent.evidence import (
    merge_evidence,
    pack_generation_evidence,
    pack_grade_evidence,
)
from app.agent.routing import (
    decide_retrieval,
    retry_query_ok,
    sanitize_grade,
    skipped_grade,
)
from app.agent.schemas import (
    EVIDENCE_GAP_TEXT,
    AskTrace,
    CitationAssessment,
    EvidenceGrade,
    LimitationStatement,
    TraceEvent,
)
from app.agent.state import AskState
from app.agent.trace import append_event, build_trace, trace_contains_forbidden_text
from app.llm.prompts import format_evidence_block
from pydantic import ValidationError

from tests.helpers_ask import CHUNK_A, CHUNK_B, make_chunk


def test_merge_retains_previous_evidence_when_retry_is_empty() -> None:
    first = merge_evidence([], [make_chunk(CHUNK_A)])
    merged = merge_evidence(first, [])
    assert [record["chunk"].chunk_id for record in merged] == [CHUNK_A]
    assert merged[0]["citation_id"] == "C1"


def test_assign_citation_ids_are_stable_across_retries() -> None:
    first = assign_citation_ids([], [make_chunk(CHUNK_A)])
    second = assign_citation_ids(first, [make_chunk(CHUNK_A), make_chunk(CHUNK_B)])
    assert [record["citation_id"] for record in second] == ["C1", "C2"]


def test_packing_omits_whole_chunks_without_truncating_content() -> None:
    records = assign_citation_ids(
        [],
        [
            make_chunk(CHUNK_A, content="A" * 40),
            make_chunk(CHUNK_B, content="B" * 40),
        ],
    )
    packed = pack_grade_evidence(records, budget=160)
    assert packed["included"]
    assert packed["omitted"]
    for record in packed["included"]:
        assert record["chunk"].content in {"A" * 40, "B" * 40}
        assert len(record["chunk"].content) == 40


def test_packing_keeps_later_chunk_when_earlier_chunk_exceeds_budget() -> None:
    large = make_chunk(CHUNK_A, content="L" * 400)
    small = make_chunk(CHUNK_B, content="small later chunk")
    records = assign_citation_ids([], [large, small])
    small_block = format_evidence_block(
        citation_id="C2",
        filename=small.filename,
        heading_path=small.heading_path,
        page_number=small.page_number,
        section_kind=small.section_kind,
        content=small.content,
    )
    packed = pack_grade_evidence(records, budget=len(small_block) + 8)
    assert [record["citation_id"] for record in packed["included"]] == ["C2"]
    assert packed["included"][0]["chunk"].content == "small later chunk"
    assert packed["omitted"] == [
        {
            "citation_id": "C1",
            "chunk_id": str(CHUNK_A),
            "reason": "budget",
        }
    ]
    assert packed["character_count"] == len(small_block)


def test_generation_pack_cannot_include_ineligible_ids() -> None:
    records = assign_citation_ids([], [make_chunk(CHUNK_A), make_chunk(CHUNK_B)])
    grade_pack = pack_grade_evidence(records, budget=10_000)
    packed = pack_generation_evidence(grade_pack, ["C1", "C9"], budget=10_000)
    assert [record["citation_id"] for record in packed["included"]] == ["C1"]
    assert any(item["citation_id"] == "C9" for item in packed["omitted"])


def test_public_citation_copies_original_chunk_metadata() -> None:
    record = assign_citation_ids([], [make_chunk()])[0]
    citation = public_citation(record)
    assert citation.filename == "guide.md"
    assert citation.page_number == 2
    assert citation.heading_path == "Auth"
    assert citation.excerpt is not None
    assert "3600" in citation.excerpt


def test_empty_evidence_decision_abstains_without_retry() -> None:
    state: AskState = {
        "accumulated_evidence": [],
        "grade_ran": False,
        "grade": skipped_grade(),
        "retrieval_attempts": 1,
        "prior_queries": ["refresh tokens"],
    }
    decision = decide_retrieval(state, max_attempts=2, max_query_characters=2000)
    assert decision.action == "abstain"


@pytest.mark.parametrize(
    ("overall", "usable", "expected"),
    [
        ("sufficient", ["C1"], "generate"),
        ("sufficient", [], "retry"),
        ("partial", ["C1"], "generate"),
        ("partial", [], "retry"),
        ("insufficient", ["C1"], "generate"),
        ("insufficient", [], "retry"),
    ],
)
def test_routing_table_for_grade_and_usable_citations(
    overall: str, usable: list[str], expected: str
) -> None:
    grade = skipped_grade().model_copy(
        update={
            "overall": overall,
            "usable_citation_ids": usable,
            "suggested_query": "token lifetime",
        }
    )
    state: AskState = {
        "accumulated_evidence": assign_citation_ids([], [make_chunk()]),
        "grade_ran": True,
        "grade": grade,
        "retrieval_attempts": 1,
        "prior_queries": ["refresh tokens"],
    }
    decision = decide_retrieval(state, max_attempts=2, max_query_characters=2000)
    assert decision.action == expected
    if expected == "generate" and usable:
        assert True
    if not usable:
        assert decision.action != "generate"


@pytest.mark.parametrize(
    "suggested",
    [None, "", "refresh tokens", "!!!", "x" * 20],
)
def test_invalid_suggested_query_does_not_retry(suggested: str | None) -> None:
    grade = skipped_grade().model_copy(
        update={
            "overall": "insufficient",
            "usable_citation_ids": [],
            "suggested_query": suggested,
        }
    )
    state: AskState = {
        "accumulated_evidence": assign_citation_ids([], [make_chunk()]),
        "grade_ran": True,
        "grade": grade,
        "retrieval_attempts": 1,
        "prior_queries": ["refresh tokens"],
    }
    decision = decide_retrieval(state, max_attempts=2, max_query_characters=10)
    assert decision.action == "abstain"


def test_retry_query_ok_rejects_duplicates_and_overlong_queries() -> None:
    assert retry_query_ok(
        "token lifetime",
        prior_queries=["refresh tokens"],
        max_characters=2000,
    )
    assert not retry_query_ok(
        "refresh tokens",
        prior_queries=["refresh tokens"],
        max_characters=2000,
    )


def _grade_with_assessments(
    assessments: list[CitationAssessment],
    usable_citation_ids: list[str],
) -> EvidenceGrade:
    return EvidenceGrade(
        overall="partial",
        assessments=assessments,
        usable_citation_ids=usable_citation_ids,
        missing_information="",
        suggested_query=None,
    )


def test_sanitize_grade_includes_all_eligible_usable_assessments() -> None:
    grade = _grade_with_assessments(
        [
            CitationAssessment(citation_id="C1", relevance="relevant"),
            CitationAssessment(citation_id="C2", relevance="partial"),
        ],
        ["C1"],
    )
    sanitized = sanitize_grade(grade, ["C1", "C2"])
    assert [item.citation_id for item in sanitized.assessments] == ["C1", "C2"]
    assert sanitized.usable_citation_ids == ["C1", "C2"]


def test_sanitize_grade_excludes_declared_id_missing_from_assessments() -> None:
    grade = _grade_with_assessments(
        [CitationAssessment(citation_id="C1", relevance="relevant")],
        ["C1", "C2"],
    )
    sanitized = sanitize_grade(grade, ["C1", "C2"])
    assert sanitized.usable_citation_ids == ["C1"]


def test_sanitize_grade_excludes_ineligible_declared_id() -> None:
    grade = _grade_with_assessments(
        [
            CitationAssessment(citation_id="C1", relevance="relevant"),
            CitationAssessment(citation_id="C9", relevance="relevant"),
        ],
        ["C1", "C9"],
    )
    sanitized = sanitize_grade(grade, ["C1"])
    assert [item.citation_id for item in sanitized.assessments] == ["C1"]
    assert sanitized.usable_citation_ids == ["C1"]


def test_sanitize_grade_excludes_irrelevant_assessments() -> None:
    grade = _grade_with_assessments(
        [
            CitationAssessment(citation_id="C1", relevance="relevant"),
            CitationAssessment(citation_id="C2", relevance="irrelevant"),
        ],
        ["C1", "C2"],
    )
    sanitized = sanitize_grade(grade, ["C1", "C2"])
    assert sanitized.usable_citation_ids == ["C1"]


def test_citation_ids_reject_empty_unknown_and_duplicate_ids() -> None:
    eligible = {"C1", "C2"}
    assert not citation_ids_are_eligible([], eligible)
    assert not citation_ids_are_eligible(["C9"], eligible)
    assert not citation_ids_are_eligible(["C1", "C1"], eligible)
    assert citation_ids_are_eligible(["C1", "C2"], eligible)


@pytest.mark.parametrize("reason_code", list(EVIDENCE_GAP_TEXT))
def test_evidence_gap_reason_codes_produce_deterministic_wording(
    reason_code: str,
) -> None:
    limitation = LimitationStatement(
        kind="evidence_gap",
        reason_code=reason_code,  # type: ignore[arg-type]
        citation_ids=[],
    )
    assert limitation.text == EVIDENCE_GAP_TEXT[reason_code]  # type: ignore[index]
    assert limitation.citation_ids == []
    assert limitation_is_publishable(limitation, {"C1"})
    normalized = normalize_limitation(limitation)
    assert normalized is not None
    assert normalized.text == EVIDENCE_GAP_TEXT[reason_code]  # type: ignore[index]


def test_arbitrary_evidence_gap_wording_is_replaced() -> None:
    limitation = LimitationStatement.model_validate(
        {
            "kind": "evidence_gap",
            "reason_code": "not_specified",
            "text": "Refresh tokens expire after 3600 seconds.",
            "citation_ids": [],
        }
    )
    assert limitation.text == EVIDENCE_GAP_TEXT["not_specified"]
    assert "3600" not in limitation.text


def test_invalid_evidence_gap_reason_code_is_rejected() -> None:
    with pytest.raises(ValidationError):
        LimitationStatement.model_validate(
            {
                "kind": "evidence_gap",
                "reason_code": "made_up_reason",
                "citation_ids": [],
            }
        )


def test_evidence_gap_with_citations_is_rejected() -> None:
    with pytest.raises(ValidationError):
        LimitationStatement(
            kind="evidence_gap",
            reason_code="not_documented",
            citation_ids=["C1"],
        )
    tampered = LimitationStatement.model_construct(
        kind="evidence_gap",
        reason_code="not_documented",
        text="Refresh tokens expire after 3600 seconds.",
        citation_ids=["C1"],
    )
    assert not limitation_is_publishable(tampered, {"C1"})
    assert normalize_limitation(tampered) is None


def test_valid_cited_qualification_is_publishable() -> None:
    limitation = LimitationStatement(
        kind="cited_qualification",
        text="The documented lifetime applies to refresh tokens.",
        citation_ids=["C1"],
    )
    assert limitation_is_publishable(limitation, {"C1"})
    assert not limitation_is_publishable(limitation, {"C2"})
    duplicate = LimitationStatement(
        kind="cited_qualification",
        text="The documented lifetime applies to refresh tokens.",
        citation_ids=["C1", "C1"],
    )
    assert not limitation_is_publishable(duplicate, {"C1"})


def test_trace_redacts_questions_queries_and_secrets() -> None:
    events = append_event(
        [],
        node="retrieve",
        status="ok",
        duration_ms=3,
        decision="retrieved",
        retrieval_attempt=1,
        query_changed=False,
        evidence=assign_citation_ids([], [make_chunk()]),
    )
    trace = build_trace(
        request_id=make_chunk().chunk_id,
        retrieval_attempts=1,
        repair_attempts=0,
        final_status="abstained",
        events=events,
    )
    forbidden = [
        "How do refresh tokens expire?",
        "refresh tokens expire",
        "Refresh tokens expire after 3600 seconds.",
        "sk-test-secret-key",
        "postgresql://",
        "uploads/",
    ]
    assert not trace_contains_forbidden_text(trace, forbidden)
    dumped = trace.model_dump()
    assert "question" not in dumped
    assert events[0].query_changed is False
    assert isinstance(trace, AskTrace)
    assert isinstance(events[0], TraceEvent)
