"""Structured-output and public Ask models."""

from __future__ import annotations

from typing import Literal, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

AskStatus = Literal["answered", "partial", "clarification_required", "abstained"]
QueryIntent = Literal[
    "documentation_question",
    "clarification_needed",
    "out_of_scope",
    "unsafe",
]
GradeOverall = Literal["sufficient", "partial", "insufficient"]
Relevance = Literal["relevant", "partial", "irrelevant"]
ResponseKind = Literal["answered", "partial"]
LimitationKind = Literal["cited_qualification", "evidence_gap"]
EvidenceGapReason = Literal[
    "not_documented",
    "not_specified",
    "insufficient_evidence",
]
EVIDENCE_GAP_TEXT: dict[EvidenceGapReason, str] = {
    "not_documented": ("The available documentation does not document this detail."),
    "not_specified": ("The available documentation does not specify this detail."),
    "insufficient_evidence": (
        "The available evidence is insufficient to determine this detail."
    ),
}
DecisionAction = Literal["retry", "generate", "abstain"]
TraceNode = Literal[
    "analyze",
    "retrieve",
    "grade",
    "retrieval_decision",
    "generate",
    "verify",
    "finalize",
]
TraceStatus = Literal["ok", "error", "skipped"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class QueryAnalysis(StrictModel):
    intent: QueryIntent
    rewritten_query: str
    needs_clarification: bool
    clarification_question: str | None = None
    reason: str = ""


class CitationAssessment(StrictModel):
    citation_id: str
    relevance: Relevance


class EvidenceGrade(StrictModel):
    overall: GradeOverall
    assessments: list[CitationAssessment] = Field(default_factory=list)
    usable_citation_ids: list[str] = Field(default_factory=list)
    missing_information: str = ""
    suggested_query: str | None = None


class GeneratedClaim(StrictModel):
    claim_id: str
    text: str
    citation_ids: list[str] = Field(min_length=1)


class LimitationStatement(StrictModel):
    kind: LimitationKind
    text: str = ""
    citation_ids: list[str] = Field(default_factory=list)
    reason_code: EvidenceGapReason | None = None

    @model_validator(mode="after")
    def validate_limitation_shape(self) -> Self:
        if self.kind == "evidence_gap":
            if self.reason_code is None:
                raise ValueError("evidence_gap requires a reason_code")
            if self.citation_ids:
                raise ValueError("evidence_gap must not include citation_ids")
            self.text = EVIDENCE_GAP_TEXT[self.reason_code]
            self.citation_ids = []
            return self
        if self.reason_code is not None:
            raise ValueError("cited_qualification must not include a reason_code")
        if not self.text.strip():
            raise ValueError("cited_qualification requires text")
        if not self.citation_ids:
            raise ValueError("cited_qualification requires citation_ids")
        return self


class GeneratedAnswer(StrictModel):
    response_kind: ResponseKind
    claims: list[GeneratedClaim] = Field(default_factory=list)
    limitations: list[LimitationStatement] = Field(default_factory=list)


class ClaimVerification(StrictModel):
    claim_id: str
    supported: bool
    citation_ids_valid: bool
    issue: str | None = None


class LimitationVerification(StrictModel):
    index: int
    supported: bool
    citation_ids_valid: bool
    issue: str | None = None


class VerificationResult(StrictModel):
    passed: bool
    claim_results: list[ClaimVerification] = Field(default_factory=list)
    limitation_results: list[LimitationVerification] = Field(default_factory=list)
    unsupported_claim_ids: list[str] = Field(default_factory=list)
    repair_instructions: str | None = None


class RetrievalDecision(StrictModel):
    action: DecisionAction
    reason: str


class PublicClaim(StrictModel):
    claim_id: str
    text: str
    citation_ids: list[str]


class PublicCitation(StrictModel):
    citation_id: str
    chunk_id: UUID
    document_id: UUID
    filename: str
    heading_path: str | None
    page_number: int | None
    section_kind: str | None
    openapi_method: str | None
    openapi_path: str | None
    openapi_operation_id: str | None
    excerpt: str | None = None


class TraceEvent(StrictModel):
    seq: int
    node: TraceNode
    status: TraceStatus
    duration_ms: int
    decision: str | None = None
    retrieval_attempt: int | None = None
    repair_attempt: int | None = None
    query_changed: bool | None = None
    evidence_chunk_ids: list[str] = Field(default_factory=list)
    citation_ids: list[str] = Field(default_factory=list)
    omitted_citation_ids: list[str] = Field(default_factory=list)
    error_code: str | None = None


class AskTrace(StrictModel):
    request_id: UUID
    retrieval_attempts: int
    repair_attempts: int
    final_status: AskStatus
    events: list[TraceEvent]


class AskResult(StrictModel):
    request_id: UUID
    collection_id: UUID
    status: AskStatus
    answer: str | None
    clarification_question: str | None
    abstention_reason: str | None
    claims: list[PublicClaim]
    citations: list[PublicCitation]
    trace: AskTrace


class AskRequest(StrictModel):
    question: str
