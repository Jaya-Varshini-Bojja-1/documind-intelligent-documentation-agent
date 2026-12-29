from __future__ import annotations

from typing import Any
from uuid import UUID

from app.agent.schemas import (
    CitationAssessment,
    ClaimVerification,
    EvidenceGrade,
    GeneratedAnswer,
    GeneratedClaim,
    LimitationStatement,
    LimitationVerification,
    QueryAnalysis,
    VerificationResult,
)
from app.config import Settings
from app.retrieval.service import EvidenceChunk

COLLECTION_ID = UUID("00000000-0000-0000-0000-000000000001")
DOCUMENT_ID = UUID("00000000-0000-0000-0000-0000000000d1")
CHUNK_A = UUID("00000000-0000-0000-0000-00000000000a")
CHUNK_B = UUID("00000000-0000-0000-0000-00000000000b")


def make_settings(monkeypatch: Any, **overrides: Any) -> Settings:
    monkeypatch.setenv(
        "DATABASE_URL",
        "postgresql://documind:documind@127.0.0.1:5432/documind",
    )
    settings = Settings(_env_file=None)
    values = {
        "gemini_api_key": "sk-test",
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "llm_fast_model": "fast-model",
        "llm_answer_model": "answer-model",
        "llm_judge_model": "judge-model",
    }
    values.update(overrides)
    return settings.model_copy(update=values)


def make_chunk(
    chunk_id: UUID = CHUNK_A,
    *,
    content: str = "Refresh tokens expire after 3600 seconds.",
    filename: str = "guide.md",
    collection_id: UUID = COLLECTION_ID,
) -> EvidenceChunk:
    return EvidenceChunk(
        chunk_id=chunk_id,
        collection_id=collection_id,
        document_id=DOCUMENT_ID,
        ordinal=0,
        content=content,
        filename=filename,
        heading_path="Auth",
        page_number=2,
        section_kind="body",
        openapi_method=None,
        openapi_path=None,
        openapi_operation_id=None,
        fts_rank=1,
        vector_rank=1,
        rrf_score=0.03,
        fts_score=0.8,
        cosine_similarity=0.9,
    )


class ScriptedLLM:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def parse(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if not self.responses:
            raise AssertionError("unexpected LLM call")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        schema = kwargs["schema"]
        if isinstance(item, schema):
            return item
        return schema.model_validate(item)


def analysis_ok(query: str = "refresh tokens expire") -> QueryAnalysis:
    return QueryAnalysis(
        intent="documentation_question",
        rewritten_query=query,
        needs_clarification=False,
        clarification_question=None,
        reason="searchable",
    )


def analysis_clarify() -> QueryAnalysis:
    return QueryAnalysis(
        intent="clarification_needed",
        rewritten_query="",
        needs_clarification=True,
        clarification_question="Which token type do you mean?",
        reason="ambiguous",
    )


def grade_sufficient(citation_id: str = "C1") -> EvidenceGrade:
    return EvidenceGrade(
        overall="sufficient",
        assessments=[CitationAssessment(citation_id=citation_id, relevance="relevant")],
        usable_citation_ids=[citation_id],
        missing_information="",
        suggested_query=None,
    )


def grade_unusable(suggested_query: str | None = "token lifetime") -> EvidenceGrade:
    return EvidenceGrade(
        overall="insufficient",
        assessments=[CitationAssessment(citation_id="C1", relevance="irrelevant")],
        usable_citation_ids=[],
        missing_information="Need token lifetime details.",
        suggested_query=suggested_query,
    )


def draft_answered(citation_id: str = "C1") -> GeneratedAnswer:
    return GeneratedAnswer(
        response_kind="answered",
        claims=[
            GeneratedClaim(
                claim_id="K1",
                text="Refresh tokens expire after 3600 seconds.",
                citation_ids=[citation_id],
            )
        ],
        limitations=[],
    )


def verify_pass(claim_id: str = "K1") -> VerificationResult:
    return VerificationResult(
        passed=True,
        claim_results=[
            ClaimVerification(
                claim_id=claim_id,
                supported=True,
                citation_ids_valid=True,
                issue=None,
            )
        ],
        limitation_results=[],
        unsupported_claim_ids=[],
        repair_instructions=None,
    )


def draft_with_limitation(
    limitation: LimitationStatement,
    citation_id: str = "C1",
) -> GeneratedAnswer:
    draft = draft_answered(citation_id)
    return draft.model_copy(update={"limitations": [limitation]})


def verify_pass_with_limitation(claim_id: str = "K1") -> VerificationResult:
    result = verify_pass(claim_id)
    return result.model_copy(
        update={
            "limitation_results": [
                LimitationVerification(
                    index=0,
                    supported=True,
                    citation_ids_valid=True,
                    issue=None,
                )
            ]
        }
    )


def verify_fail(claim_id: str = "K1") -> VerificationResult:
    return VerificationResult(
        passed=False,
        claim_results=[
            ClaimVerification(
                claim_id=claim_id,
                supported=False,
                citation_ids_valid=True,
                issue="unsupported",
            )
        ],
        limitation_results=[],
        unsupported_claim_ids=[claim_id],
        repair_instructions="Drop unsupported claims.",
    )
