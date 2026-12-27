"""Evaluation-only Finalize node for variant E. Does not call Verify."""

from __future__ import annotations

import time
from typing import Any

from app.agent.citations import (
    claim_citations_valid,
    included_citation_ids,
    limitation_is_publishable,
    normalize_limitation,
    public_citation,
)
from app.agent.runtime import AskRuntime
from app.agent.schemas import AskResult, PublicClaim, QueryAnalysis
from app.agent.state import AskState
from app.agent.trace import append_event, build_trace


def finalize_no_verify_node(state: AskState, runtime: AskRuntime) -> dict[str, Any]:
    started = time.perf_counter()
    analysis = state.get("analysis")
    result = assemble_unverified_result(state, analysis)
    events = append_event(
        state.get("trace") or [],
        node="finalize",
        status="ok",
        duration_ms=int((time.perf_counter() - started) * 1000),
        decision=result.status,
        citation_ids=[item.citation_id for item in result.citations],
        retrieval_attempt=state.get("retrieval_attempts"),
        repair_attempt=0,
    )
    result = result.model_copy(
        update={
            "trace": build_trace(
                request_id=state["request_id"],
                retrieval_attempts=int(state.get("retrieval_attempts") or 0),
                repair_attempts=0,
                final_status=result.status,
                events=events,
            )
        }
    )
    return {"final": result, "trace": events, "repair_attempts": 0}


def assemble_unverified_result(
    state: AskState, analysis: QueryAnalysis | None
) -> AskResult:
    request_id = state["request_id"]
    collection_id = state["collection_id"]
    empty_trace = build_trace(
        request_id=request_id,
        retrieval_attempts=int(state.get("retrieval_attempts") or 0),
        repair_attempts=0,
        final_status="abstained",
        events=state.get("trace") or [],
    )
    if analysis is not None and (
        analysis.needs_clarification or analysis.intent == "clarification_needed"
    ):
        question = (analysis.clarification_question or "").strip() or (
            "Please clarify the documentation question."
        )
        return AskResult(
            request_id=request_id,
            collection_id=collection_id,
            status="clarification_required",
            answer=None,
            clarification_question=question,
            abstention_reason=None,
            claims=[],
            citations=[],
            trace=empty_trace,
        )
    if analysis is not None and analysis.intent in {"unsafe", "out_of_scope"}:
        reason = "unsafe_question" if analysis.intent == "unsafe" else "out_of_scope"
        return _abstain(state, reason, empty_trace)

    generation_pack = state.get("generation_pack")
    draft = state.get("draft")
    eligible = included_citation_ids(generation_pack)
    draft_claims = list(draft.claims) if draft is not None else []
    draft_limitations = list(draft.limitations) if draft is not None else []
    kept_claims = [
        claim for claim in draft_claims if claim_citations_valid(claim, eligible)
    ]
    kept_limitations = []
    dropped_cited_qualification = False
    for limitation in draft_limitations:
        # Cited qualifications require M4 Verify support. Variant E never
        # runs that judge, so they cannot be published.
        if limitation.kind == "cited_qualification":
            dropped_cited_qualification = True
            continue
        normalized = normalize_limitation(limitation)
        if normalized is not None and limitation_is_publishable(normalized, eligible):
            kept_limitations.append(normalized)
    if not kept_claims:
        return _abstain(state, "insufficient_evidence", empty_trace)

    used_ids: list[str] = []
    for claim in kept_claims:
        for citation_id in claim.citation_ids:
            if citation_id not in used_ids:
                used_ids.append(citation_id)
    for limitation in kept_limitations:
        for citation_id in limitation.citation_ids:
            if citation_id not in used_ids:
                used_ids.append(citation_id)
    records = {
        record["citation_id"]: record
        for record in (generation_pack["included"] if generation_pack else [])
    }
    citations = [
        public_citation(records[citation_id])
        for citation_id in used_ids
        if citation_id in records
    ]
    answer_parts = [claim.text.strip() for claim in kept_claims if claim.text.strip()]
    answer_parts.extend(
        limitation.text.strip()
        for limitation in kept_limitations
        if limitation.text.strip()
    )
    answer = " ".join(answer_parts).strip()
    if not answer:
        return _abstain(state, "insufficient_evidence", empty_trace)

    grade = state.get("grade")
    dropped = len(kept_claims) < len(draft_claims)
    omitted_usable = bool(generation_pack and generation_pack["omitted"])
    has_gap = any(item.kind == "evidence_gap" for item in kept_limitations)
    partial = (
        grade is None
        or grade.overall != "sufficient"
        or dropped
        or omitted_usable
        or has_gap
        or dropped_cited_qualification
    )
    return AskResult(
        request_id=request_id,
        collection_id=collection_id,
        status="partial" if partial else "answered",
        answer=answer,
        clarification_question=None,
        abstention_reason=None,
        claims=[
            PublicClaim(
                claim_id=claim.claim_id,
                text=claim.text,
                citation_ids=list(claim.citation_ids),
            )
            for claim in kept_claims
        ],
        citations=citations,
        trace=empty_trace,
    )


def _abstain(state: AskState, reason: str, trace: Any) -> AskResult:
    return AskResult(
        request_id=state["request_id"],
        collection_id=state["collection_id"],
        status="abstained",
        answer=None,
        clarification_question=None,
        abstention_reason=reason,
        claims=[],
        citations=[],
        trace=trace,
    )
