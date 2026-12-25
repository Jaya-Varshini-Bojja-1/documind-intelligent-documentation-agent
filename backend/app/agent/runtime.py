"""Injectable runtime dependencies for Ask graph nodes."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from uuid import UUID

import psycopg

from app.agent.schemas import (
    EvidenceGrade,
    GeneratedAnswer,
    QueryAnalysis,
    VerificationResult,
)
from app.config import Settings
from app.ingest.embeddings import EmbeddingsClient
from app.llm.client import LLMClient
from app.retrieval import service as retrieval_service
from app.retrieval.service import EvidenceChunk


@dataclass
class AskRuntime:
    settings: Settings
    llm: LLMClient
    embeddings: EmbeddingsClient | None = None
    connection: psycopg.Connection | None = None
    retrieve: Callable[..., list[EvidenceChunk]] | None = None

    def retrieve_evidence(self, collection_id: UUID, query: str) -> list[EvidenceChunk]:
        retrieve = (
            self.retrieve
            if self.retrieve is not None
            else retrieval_service.retrieve_evidence
        )
        return retrieve(
            collection_id,
            query,
            settings=self.settings,
            embeddings=self.embeddings,
            connection=self.connection,
        )

    def analyze(self, question: str) -> QueryAnalysis:
        from app.llm.prompts import ANALYZE_INSTRUCTIONS

        return self.llm.parse(
            model=self.settings.llm_fast_model,
            schema=QueryAnalysis,
            instructions=ANALYZE_INSTRUCTIONS,
            input_text=f"Question:\n{question}",
        )

    def grade(self, question: str, evidence_text: str) -> EvidenceGrade:
        from app.llm.prompts import GRADE_INSTRUCTIONS

        return self.llm.parse(
            model=self.settings.llm_judge_model,
            schema=EvidenceGrade,
            instructions=GRADE_INSTRUCTIONS,
            input_text=f"Question:\n{question}\n\n{evidence_text}",
        )

    def generate(
        self, question: str, evidence_text: str, repair_notes: str
    ) -> GeneratedAnswer:
        from app.llm.prompts import GENERATE_INSTRUCTIONS

        extra = f"\n\nRepair notes:\n{repair_notes}" if repair_notes else ""
        return self.llm.parse(
            model=self.settings.llm_answer_model,
            schema=GeneratedAnswer,
            instructions=GENERATE_INSTRUCTIONS,
            input_text=f"Question:\n{question}\n\n{evidence_text}{extra}",
        )

    def verify(
        self, question: str, draft_text: str, evidence_text: str
    ) -> VerificationResult:
        from app.llm.prompts import VERIFY_INSTRUCTIONS

        return self.llm.parse(
            model=self.settings.llm_judge_model,
            schema=VerificationResult,
            instructions=VERIFY_INSTRUCTIONS,
            input_text=(
                "Question:\n"
                f"{question}\n\nDraft claims:\n{draft_text}\n\n{evidence_text}"
            ),
        )


def require_ask_configuration(settings: Settings) -> None:
    from app.agent.errors import AskConfigError

    if not settings.openai_api_key:
        raise AskConfigError(
            "OPENAI_API_KEY is required to answer questions. "
            "Set OPENAI_API_KEY in the environment and retry."
        )
    missing = [
        name
        for name, value in (
            ("LLM_FAST_MODEL", settings.llm_fast_model),
            ("LLM_ANSWER_MODEL", settings.llm_answer_model),
            ("LLM_JUDGE_MODEL", settings.llm_judge_model),
            ("EMBEDDING_MODEL", settings.embedding_model),
        )
        if not value
    ]
    if missing:
        raise AskConfigError(
            "Ask requires OPENAI_API_KEY, EMBEDDING_MODEL, LLM_FAST_MODEL, "
            "LLM_ANSWER_MODEL, and LLM_JUDGE_MODEL."
        )
