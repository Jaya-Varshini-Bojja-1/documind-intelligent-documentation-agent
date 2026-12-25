"""Deterministic Ask routing, retry queries, and stopping rules."""

from __future__ import annotations

from collections.abc import Sequence

from app.agent.schemas import EvidenceGrade, QueryAnalysis, RetrievalDecision
from app.agent.state import AskState


def normalize_query(query: str) -> str:
    return " ".join(query.strip().split()).lower()


def query_looks_searchable(query: str) -> bool:
    return any(character.isalnum() for character in query)


def retry_query_ok(
    suggested_query: str | None,
    *,
    prior_queries: Sequence[str],
    max_characters: int,
) -> bool:
    if suggested_query is None:
        return False
    trimmed = suggested_query.strip()
    if not trimmed:
        return False
    if len(trimmed) > max_characters:
        return False
    if not query_looks_searchable(trimmed):
        return False
    normalized = normalize_query(trimmed)
    return normalized not in {normalize_query(item) for item in prior_queries}


def route_after_analyze(analysis: QueryAnalysis) -> str:
    if analysis.needs_clarification or analysis.intent == "clarification_needed":
        return "finalize"
    if analysis.intent in {"unsafe", "out_of_scope"}:
        return "finalize"
    return "retrieve"


def decide_retrieval(
    state: AskState,
    *,
    max_attempts: int,
    max_query_characters: int,
) -> RetrievalDecision:
    accumulated = state.get("accumulated_evidence") or []
    grade = state.get("grade")
    grade_ran = bool(state.get("grade_ran"))
    usable_count = 0 if grade is None else len(grade.usable_citation_ids)
    attempts = int(state.get("retrieval_attempts") or 0)
    prior_queries = state.get("prior_queries") or []
    suggested = None if grade is None else grade.suggested_query

    if not accumulated or not grade_ran:
        return RetrievalDecision(action="abstain", reason="no_evidence")

    if usable_count >= 1:
        if grade is not None and grade.overall == "sufficient":
            return RetrievalDecision(action="generate", reason="sufficient")
        return RetrievalDecision(action="generate", reason="partial")

    can_retry = (
        grade_ran
        and attempts < max_attempts
        and retry_query_ok(
            suggested,
            prior_queries=prior_queries,
            max_characters=max_query_characters,
        )
    )
    if can_retry:
        return RetrievalDecision(action="retry", reason="retry")
    return RetrievalDecision(action="abstain", reason="unusable_evidence")


def route_after_decision(decision: RetrievalDecision) -> str:
    if decision.action == "retry":
        return "retrieve"
    if decision.action == "generate":
        return "generate"
    return "finalize"


def route_after_verify(
    *,
    passed: bool,
    repair_attempts: int,
    max_repair_attempts: int,
) -> str:
    if passed:
        return "finalize"
    if repair_attempts < max_repair_attempts:
        return "generate"
    return "finalize"


def sanitize_grade(
    grade: EvidenceGrade,
    eligible_ids: Sequence[str],
) -> EvidenceGrade:
    allowed = set(eligible_ids)
    assessments = []
    seen: set[str] = set()
    for item in grade.assessments:
        if item.citation_id not in allowed or item.citation_id in seen:
            continue
        seen.add(item.citation_id)
        assessments.append(item)
    usable_ids = [
        item.citation_id
        for item in assessments
        if item.relevance in {"relevant", "partial"}
    ]
    return grade.model_copy(
        update={
            "assessments": assessments,
            "usable_citation_ids": usable_ids,
        }
    )


def skipped_grade() -> EvidenceGrade:
    return EvidenceGrade(
        overall="insufficient",
        assessments=[],
        usable_citation_ids=[],
        missing_information="",
        suggested_query=None,
    )
