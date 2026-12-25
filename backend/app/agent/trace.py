"""Privacy-safe Ask trace helpers."""

from __future__ import annotations

from collections.abc import Sequence
from uuid import UUID

from app.agent.schemas import AskStatus, AskTrace, TraceEvent, TraceNode, TraceStatus
from app.agent.state import EvidenceRecord, PackedEvidence

SAFE_ERROR_CODES = frozenset(
    {
        "llm_timeout",
        "llm_provider",
        "llm_response",
        "llm_config",
        "retrieval_query",
        "not_found",
        "database",
        "execution",
    }
)


def append_event(
    events: Sequence[TraceEvent],
    *,
    node: TraceNode,
    status: TraceStatus,
    duration_ms: int,
    decision: str | None = None,
    retrieval_attempt: int | None = None,
    repair_attempt: int | None = None,
    query_changed: bool | None = None,
    evidence: Sequence[EvidenceRecord] | None = None,
    pack: PackedEvidence | None = None,
    citation_ids: Sequence[str] | None = None,
    error_code: str | None = None,
) -> list[TraceEvent]:
    chunk_ids: list[str] = []
    included_ids: list[str] = list(citation_ids or [])
    omitted_ids: list[str] = []
    if pack is not None:
        chunk_ids = [str(record["chunk"].chunk_id) for record in pack["included"]]
        if not included_ids:
            included_ids = [record["citation_id"] for record in pack["included"]]
        omitted_ids = [item["citation_id"] for item in pack["omitted"]]
    elif evidence is not None:
        chunk_ids = [str(record["chunk"].chunk_id) for record in evidence]
        if not included_ids:
            included_ids = [record["citation_id"] for record in evidence]

    safe_error = error_code if error_code in SAFE_ERROR_CODES else None
    event = TraceEvent(
        seq=len(events) + 1,
        node=node,
        status=status,
        duration_ms=max(duration_ms, 0),
        decision=decision,
        retrieval_attempt=retrieval_attempt,
        repair_attempt=repair_attempt,
        query_changed=query_changed,
        evidence_chunk_ids=chunk_ids,
        citation_ids=included_ids,
        omitted_citation_ids=omitted_ids,
        error_code=safe_error,
    )
    return [*events, event]


def build_trace(
    *,
    request_id: UUID,
    retrieval_attempts: int,
    repair_attempts: int,
    final_status: AskStatus,
    events: Sequence[TraceEvent],
) -> AskTrace:
    return AskTrace(
        request_id=request_id,
        retrieval_attempts=retrieval_attempts,
        repair_attempts=repair_attempts,
        final_status=final_status,
        events=list(events),
    )


def trace_contains_forbidden_text(trace: AskTrace, forbidden: Sequence[str]) -> bool:
    payload = trace.model_dump_json()
    return any(item and item in payload for item in forbidden)
