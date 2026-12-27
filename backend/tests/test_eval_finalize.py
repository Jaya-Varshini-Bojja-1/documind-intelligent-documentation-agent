from __future__ import annotations

from uuid import uuid4

from app.agent.schemas import GeneratedAnswer, GeneratedClaim, LimitationStatement
from app.evaluation.finalize import assemble_unverified_result
from app.evaluation.graph_no_verify import ask_without_verification

from tests.helpers_ask import (
    ScriptedLLM,
    analysis_ok,
    draft_answered,
    grade_sufficient,
    make_chunk,
    make_settings,
)


def test_unverified_finalize_publishes_eligible_draft_claims() -> None:
    chunk = make_chunk()
    pack = {
        "operation": "generate",
        "included": [{"citation_id": "C1", "chunk": chunk}],
        "omitted": [],
        "character_count": 10,
    }
    state = {
        "request_id": uuid4(),
        "collection_id": chunk.collection_id,
        "question": "When do tokens expire?",
        "analysis": analysis_ok(),
        "generation_pack": pack,
        "draft": draft_answered(),
        "grade": grade_sufficient(),
        "verified_claims": [],
        "verified_limitations": [],
        "trace": [],
        "retrieval_attempts": 1,
        "repair_attempts": 0,
    }
    result = assemble_unverified_result(state, state["analysis"])
    assert result.status == "answered"
    assert result.claims[0].text == "Refresh tokens expire after 3600 seconds."


def test_unverified_finalize_drops_ineligible_citations_and_normalizes_gaps() -> None:
    chunk = make_chunk()
    pack = {
        "operation": "generate",
        "included": [{"citation_id": "C1", "chunk": chunk}],
        "omitted": [],
        "character_count": 10,
    }
    draft = GeneratedAnswer(
        response_kind="answered",
        claims=[
            GeneratedClaim(claim_id="K1", text="Supported.", citation_ids=["C1"]),
            GeneratedClaim(claim_id="K2", text="Invented.", citation_ids=["C9"]),
        ],
        limitations=[
            LimitationStatement(
                kind="evidence_gap",
                text="ignore me",
                citation_ids=[],
                reason_code="not_documented",
            )
        ],
    )
    state = {
        "request_id": uuid4(),
        "collection_id": chunk.collection_id,
        "question": "When do tokens expire?",
        "analysis": analysis_ok(),
        "generation_pack": pack,
        "draft": draft,
        "grade": grade_sufficient(),
        "trace": [],
        "retrieval_attempts": 1,
    }
    result = assemble_unverified_result(state, state["analysis"])
    assert [claim.claim_id for claim in result.claims] == ["K1"]
    assert result.status == "partial"


def test_unverified_finalize_excludes_cited_qualifications() -> None:
    chunk = make_chunk()
    pack = {
        "operation": "generate",
        "included": [{"citation_id": "C1", "chunk": chunk}],
        "omitted": [],
        "character_count": 10,
    }
    draft = GeneratedAnswer(
        response_kind="answered",
        claims=[
            GeneratedClaim(
                claim_id="K1",
                text="Refresh tokens expire after 3600 seconds.",
                citation_ids=["C1"],
            )
        ],
        limitations=[
            LimitationStatement(
                kind="cited_qualification",
                text="This applies only to refresh tokens.",
                citation_ids=["C1"],
            )
        ],
    )
    state = {
        "request_id": uuid4(),
        "collection_id": chunk.collection_id,
        "question": "When do tokens expire?",
        "analysis": analysis_ok(),
        "generation_pack": pack,
        "draft": draft,
        "grade": grade_sufficient(),
        "trace": [],
        "retrieval_attempts": 1,
    }
    result = assemble_unverified_result(state, state["analysis"])
    assert result.status == "partial"
    assert "This applies only to refresh tokens." not in (result.answer or "")
    assert [claim.claim_id for claim in result.claims] == ["K1"]


def test_variant_e_never_calls_verify(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    llm = ScriptedLLM([analysis_ok(), grade_sufficient(), draft_answered()])
    monkeypatch.setattr(
        "app.evaluation.graph_no_verify.get_collection",
        lambda *args, **kwargs: None,
    )
    result = ask_without_verification(
        make_chunk().collection_id,
        "How long do refresh tokens last?",
        settings=settings,
        llm=llm,
        retrieve=lambda *args, **kwargs: [make_chunk()],
    )
    assert result.status in {"answered", "partial"}
    schemas = [call["schema"].__name__ for call in llm.calls]
    assert "VerificationResult" not in schemas
    assert schemas == ["QueryAnalysis", "EvidenceGrade", "GeneratedAnswer"]
