"""Plain-function LangGraph nodes for the Ask workflow."""

from __future__ import annotations

import logging
import time
from typing import Any

from app.agent.citations import (
    claim_citations_valid,
    included_citation_ids,
    limitation_citations_valid,
    limitation_is_publishable,
    normalize_limitation,
    public_citation,
)
from app.agent.errors import AskExecutionError
from app.agent.evidence import (
    merge_evidence,
    pack_generation_evidence,
    pack_grade_evidence,
    packed_blocks,
    reuse_generation_pack,
)
from app.agent.routing import (
    decide_retrieval,
    normalize_query,
    route_after_analyze,
    sanitize_grade,
    skipped_grade,
)
from app.agent.runtime import AskRuntime
from app.agent.schemas import (
    AskResult,
    AskStatus,
    GeneratedClaim,
    LimitationStatement,
    PublicClaim,
    QueryAnalysis,
    TraceStatus,
)
from app.agent.state import AskState, PackedEvidence
from app.agent.trace import append_event, build_trace
from app.llm.errors import LLMConfigError, LLMResponseError, LLMTimeoutError
from app.llm.prompts import pack_untrusted_evidence
from app.retrieval.errors import RetrievalQueryError

logger = logging.getLogger(__name__)


def analyze_node(state: AskState, runtime: AskRuntime) -> dict[str, Any]:
    started = time.perf_counter()
    analysis = runtime.analyze(state["question"])
    rewritten = analysis.rewritten_query.strip() or state["question"]
    next_node = route_after_analyze(analysis)
    if next_node == "finalize" and (
        analysis.needs_clarification or analysis.intent == "clarification_needed"
    ):
        decision = "clarification_required"
    elif next_node == "finalize":
        decision = "abstain"
    else:
        decision = "retrieve"
    logger.info("Ask analyze completed", extra={"request_id": str(state["request_id"])})
    return {
        "analysis": analysis,
        "active_query": rewritten,
        "trace": append_event(
            state.get("trace") or [],
            node="analyze",
            status="ok",
            duration_ms=_duration_ms(started),
            decision=decision,
        ),
    }


def retrieve_node(state: AskState, runtime: AskRuntime) -> dict[str, Any]:
    started = time.perf_counter()
    query = (state.get("active_query") or state["question"]).strip()
    previous = list(state.get("accumulated_evidence") or [])
    prior = list(state.get("prior_queries") or [])
    attempts = int(state.get("retrieval_attempts") or 0) + 1
    query_changed = bool(prior) and normalize_query(query) != normalize_query(prior[-1])
    chunks = []
    status: TraceStatus = "ok"
    error_code = None
    try:
        chunks = runtime.retrieve_evidence(state["collection_id"], query)
    except RetrievalQueryError:
        chunks = []
        error_code = "retrieval_query"
    merged = merge_evidence(previous, chunks)
    prior.append(query)
    logger.info(
        "Ask retrieve completed",
        extra={
            "request_id": str(state["request_id"]),
            "result_count": len(chunks),
            "accumulated_count": len(merged),
        },
    )
    return {
        "accumulated_evidence": merged,
        "prior_queries": prior,
        "retrieval_attempts": attempts,
        "trace": append_event(
            state.get("trace") or [],
            node="retrieve",
            status=status,
            duration_ms=_duration_ms(started),
            decision="retrieved",
            retrieval_attempt=attempts,
            query_changed=query_changed if attempts > 1 else False,
            evidence=merged,
            error_code=error_code,
        ),
    }


def grade_node(state: AskState, runtime: AskRuntime) -> dict[str, Any]:
    started = time.perf_counter()
    accumulated = list(state.get("accumulated_evidence") or [])
    pack = pack_grade_evidence(
        accumulated,
        budget=runtime.settings.agent_max_evidence_characters,
    )
    if not accumulated or not pack["included"]:
        grade = skipped_grade()
        return {
            "grade_pack": pack,
            "grade": grade,
            "grade_ran": False,
            "trace": append_event(
                state.get("trace") or [],
                node="grade",
                status="skipped",
                duration_ms=_duration_ms(started),
                decision="skip",
                pack=pack,
            ),
        }

    raw_grade = runtime.grade(
        state["question"],
        pack_untrusted_evidence(packed_blocks(pack)),
    )
    grade = sanitize_grade(
        raw_grade,
        [record["citation_id"] for record in pack["included"]],
    )
    logger.info("Ask grade completed", extra={"request_id": str(state["request_id"])})
    return {
        "grade_pack": pack,
        "grade": grade,
        "grade_ran": True,
        "trace": append_event(
            state.get("trace") or [],
            node="grade",
            status="ok",
            duration_ms=_duration_ms(started),
            decision=grade.overall,
            pack=pack,
        ),
    }


def retrieval_decision_node(state: AskState, runtime: AskRuntime) -> dict[str, Any]:
    started = time.perf_counter()
    decision = decide_retrieval(
        state,
        max_attempts=runtime.settings.agent_max_retrieval_attempts,
        max_query_characters=runtime.settings.retrieval_max_query_characters,
    )
    updates: dict[str, Any] = {
        "decision": decision,
        "trace": append_event(
            state.get("trace") or [],
            node="retrieval_decision",
            status="ok",
            duration_ms=_duration_ms(started),
            decision=decision.action
            if decision.action != "generate"
            else (
                "generate" if decision.reason == "sufficient" else "generate_partial"
            ),
            retrieval_attempt=state.get("retrieval_attempts"),
            query_changed=decision.action == "retry",
            evidence=state.get("accumulated_evidence") or [],
        ),
    }
    grade = state.get("grade")
    if decision.action == "retry" and grade is not None:
        suggested = grade.suggested_query
        if suggested:
            updates["active_query"] = suggested.strip()
    return updates


def generate_node(state: AskState, runtime: AskRuntime) -> dict[str, Any]:
    started = time.perf_counter()
    grade = state.get("grade")
    grade_pack = state.get("grade_pack")
    usable = [] if grade is None else list(grade.usable_citation_ids)
    pack: PackedEvidence
    if grade_pack is None:
        pack = {
            "operation": "generate",
            "included": [],
            "omitted": [],
            "character_count": 0,
        }
    else:
        pack = pack_generation_evidence(
            grade_pack,
            usable,
            budget=runtime.settings.agent_max_evidence_characters,
        )
    if not pack["included"]:
        return {
            "generation_pack": pack,
            "draft": None,
            "trace": append_event(
                state.get("trace") or [],
                node="generate",
                status="skipped",
                duration_ms=_duration_ms(started),
                decision="skip",
                pack=pack,
                repair_attempt=state.get("repair_attempts"),
            ),
        }

    repair_notes = ""
    verification = state.get("verification")
    if verification is not None and verification.repair_instructions:
        repair_notes = verification.repair_instructions
    draft = runtime.generate(
        state["question"],
        pack_untrusted_evidence(packed_blocks(pack)),
        repair_notes,
    )
    logger.info(
        "Ask generate completed",
        extra={"request_id": str(state["request_id"])},
    )
    return {
        "generation_pack": pack,
        "draft": draft,
        "trace": append_event(
            state.get("trace") or [],
            node="generate",
            status="ok",
            duration_ms=_duration_ms(started),
            decision=draft.response_kind,
            pack=pack,
            repair_attempt=state.get("repair_attempts"),
        ),
    }


def verify_node(state: AskState, runtime: AskRuntime) -> dict[str, Any]:
    started = time.perf_counter()
    draft = state.get("draft")
    generation_pack = state.get("generation_pack")
    if draft is None or generation_pack is None or not generation_pack["included"]:
        return {
            "verification": None,
            "verified_claims": [],
            "verified_limitations": [],
            "trace": append_event(
                state.get("trace") or [],
                node="verify",
                status="skipped",
                duration_ms=_duration_ms(started),
                decision="skip",
            ),
        }

    verify_pack = reuse_generation_pack(generation_pack)
    eligible = included_citation_ids(generation_pack)
    judge = runtime.verify(
        state["question"],
        draft.model_dump_json(),
        pack_untrusted_evidence(packed_blocks(verify_pack)),
    )
    verified_claims: list[GeneratedClaim] = []
    verified_limitations: list[LimitationStatement] = []
    forced_fail = False

    judge_claims = {item.claim_id: item for item in judge.claim_results}
    for claim in draft.claims:
        citations_ok = claim_citations_valid(claim, eligible)
        judged = judge_claims.get(claim.claim_id)
        supported = bool(judged and judged.supported and judged.citation_ids_valid)
        if citations_ok and supported:
            verified_claims.append(claim)
        else:
            forced_fail = True

    judge_limits = {item.index: item for item in judge.limitation_results}
    for index, limitation in enumerate(draft.limitations):
        citations_ok = limitation_citations_valid(limitation, eligible)
        limit_judged = judge_limits.get(index)
        if limitation.kind == "evidence_gap":
            normalized = normalize_limitation(limitation)
            if normalized is not None and limitation_is_publishable(
                normalized, eligible
            ):
                verified_limitations.append(normalized)
            else:
                forced_fail = True
            continue
        supported = bool(
            limit_judged and limit_judged.supported and limit_judged.citation_ids_valid
        )
        if citations_ok and supported:
            verified_limitations.append(limitation)
        else:
            forced_fail = True

    passed = bool(judge.passed) and not forced_fail and bool(verified_claims)
    if not draft.claims:
        passed = False
        forced_fail = True

    result = judge.model_copy(
        update={
            "passed": passed,
            "unsupported_claim_ids": [
                claim.claim_id
                for claim in draft.claims
                if claim.claim_id not in {item.claim_id for item in verified_claims}
            ],
        }
    )
    logger.info("Ask verify completed", extra={"request_id": str(state["request_id"])})
    return {
        "verification": result,
        "verified_claims": verified_claims,
        "verified_limitations": verified_limitations,
        "trace": append_event(
            state.get("trace") or [],
            node="verify",
            status="ok",
            duration_ms=_duration_ms(started),
            decision="pass" if passed else "fail",
            pack=verify_pack,
            repair_attempt=state.get("repair_attempts"),
        ),
    }


def finalize_node(state: AskState, runtime: AskRuntime) -> dict[str, Any]:
    started = time.perf_counter()
    analysis = state.get("analysis")
    result = _assemble_result(state, analysis)
    events = append_event(
        state.get("trace") or [],
        node="finalize",
        status="ok",
        duration_ms=_duration_ms(started),
        decision=result.status,
        citation_ids=[item.citation_id for item in result.citations],
        retrieval_attempt=state.get("retrieval_attempts"),
        repair_attempt=state.get("repair_attempts"),
    )
    result = result.model_copy(
        update={
            "trace": build_trace(
                request_id=state["request_id"],
                retrieval_attempts=int(state.get("retrieval_attempts") or 0),
                repair_attempts=int(state.get("repair_attempts") or 0),
                final_status=result.status,
                events=events,
            )
        }
    )
    logger.info(
        "Ask finalize completed",
        extra={
            "request_id": str(state["request_id"]),
            "status": result.status,
        },
    )
    return {"final": result, "trace": events}


def _assemble_result(state: AskState, analysis: QueryAnalysis | None) -> AskResult:
    request_id = state["request_id"]
    collection_id = state["collection_id"]
    empty_trace = build_trace(
        request_id=request_id,
        retrieval_attempts=int(state.get("retrieval_attempts") or 0),
        repair_attempts=int(state.get("repair_attempts") or 0),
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
    verified_claims = list(state.get("verified_claims") or [])
    verified_limitations = list(state.get("verified_limitations") or [])
    eligible = included_citation_ids(generation_pack)
    kept_claims = [
        claim for claim in verified_claims if claim_citations_valid(claim, eligible)
    ]
    kept_limitations = []
    for limitation in verified_limitations:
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
    draft = state.get("draft")
    draft_claims = draft.claims if draft is not None else []
    dropped = len(kept_claims) < len(draft_claims)
    omitted_usable = bool(generation_pack and generation_pack["omitted"])
    has_gap = any(item.kind == "evidence_gap" for item in kept_limitations)
    verification = state.get("verification")
    partial = (
        grade is None
        or grade.overall != "sufficient"
        or dropped
        or omitted_usable
        or has_gap
        or (verification is not None and not verification.passed)
    )
    status: AskStatus = "partial" if partial else "answered"
    return AskResult(
        request_id=request_id,
        collection_id=collection_id,
        status=status,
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


def _duration_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


def map_node_error(exc: Exception) -> str:
    if isinstance(exc, LLMTimeoutError):
        return "llm_timeout"
    if isinstance(exc, LLMResponseError):
        return "llm_response"
    if isinstance(exc, LLMConfigError):
        return "llm_config"
    if isinstance(exc, AskExecutionError):
        return "execution"
    return "llm_provider"
