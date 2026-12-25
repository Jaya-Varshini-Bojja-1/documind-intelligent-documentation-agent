"""Typed LangGraph state for the Ask workflow."""

from __future__ import annotations

from typing import Any, Literal, TypedDict
from uuid import UUID

from app.agent.schemas import (
    AskResult,
    EvidenceGrade,
    GeneratedAnswer,
    GeneratedClaim,
    QueryAnalysis,
    RetrievalDecision,
    TraceEvent,
    VerificationResult,
)
from app.retrieval.service import EvidenceChunk

PackOperation = Literal["grade", "generate", "verify"]
OmitReason = Literal["budget", "not_eligible", "empty_content"]


class EvidenceRecord(TypedDict):
    citation_id: str
    chunk: EvidenceChunk


class OmittedEvidence(TypedDict):
    citation_id: str
    chunk_id: str
    reason: OmitReason


class PackedEvidence(TypedDict):
    operation: PackOperation
    included: list[EvidenceRecord]
    omitted: list[OmittedEvidence]
    character_count: int


class AskState(TypedDict, total=False):
    request_id: UUID
    collection_id: UUID
    question: str
    analysis: QueryAnalysis | None
    active_query: str
    prior_queries: list[str]
    retrieval_attempts: int
    repair_attempts: int
    accumulated_evidence: list[EvidenceRecord]
    grade_ran: bool
    grade_pack: PackedEvidence | None
    generation_pack: PackedEvidence | None
    grade: EvidenceGrade | None
    decision: RetrievalDecision | None
    draft: GeneratedAnswer | None
    verification: VerificationResult | None
    verified_claims: list[GeneratedClaim]
    verified_limitations: list[Any]
    final: AskResult | None
    trace: list[TraceEvent]
    error_code: str | None
