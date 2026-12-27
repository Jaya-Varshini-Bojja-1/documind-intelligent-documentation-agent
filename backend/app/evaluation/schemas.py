"""Pydantic models for the evaluation dataset, locators, and judge outputs."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

SplitName = Literal["dev", "test"]
ExpectedBehavior = Literal["answer", "abstain", "clarify"]
VariantName = Literal["A", "B", "C", "D", "E"]
ItemStatus = Literal[
    "ok",
    "timeout",
    "provider_error",
    "retrieval_error",
    "judge_error",
    "invalid_output",
]
RerankStatus = Literal["ok", "malformed", "timeout", "provider_error", "skipped"]

ADDITIONAL_LOCATOR_FIELDS = (
    "heading_path",
    "page_number",
    "section_kind",
    "openapi_method",
    "openapi_path",
    "openapi_operation_id",
    "excerpt",
)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GoldLocator(StrictModel):
    filename: str = Field(min_length=1)
    heading_path: str | None = None
    page_number: int | None = Field(default=None, ge=1)
    section_kind: str | None = None
    openapi_method: str | None = None
    openapi_path: str | None = None
    openapi_operation_id: str | None = None
    excerpt: str | None = None

    @model_validator(mode="after")
    def require_additional_field(self) -> Self:
        extras = [
            getattr(self, name)
            for name in ADDITIONAL_LOCATOR_FIELDS
            if getattr(self, name) not in (None, "")
        ]
        if not extras:
            raise ValueError(
                "Gold locators require filename plus at least one identifying field"
            )
        return self


class EvalQuestion(StrictModel):
    id: str = Field(min_length=1)
    split: SplitName
    category: str = Field(min_length=1)
    question: str = Field(min_length=1)
    expected_behavior: ExpectedBehavior
    expected_answer: str = ""
    answer_aliases: list[str] = Field(default_factory=list)
    must_include: list[str] = Field(default_factory=list)
    must_not_include: list[str] = Field(default_factory=list)
    expected_evidence: list[GoldLocator] = Field(default_factory=list)
    notes: str | None = None


class ExecutionQuestion(StrictModel):
    """Question text exposed to variant execution. Gold fields are omitted."""

    id: str
    question: str


class RerankResult(StrictModel):
    ordered_citation_ids: list[str]


class CorrectnessJudgement(StrictModel):
    correct: bool
    complete: bool
    missing_expected_facts: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    rationale: str = Field(min_length=1)


class ClaimFaithfulness(StrictModel):
    claim_id: str
    supported: bool


class FaithfulnessJudgement(StrictModel):
    faithful: bool
    claims: list[ClaimFaithfulness] = Field(default_factory=list)
    rationale: str = Field(min_length=1)
