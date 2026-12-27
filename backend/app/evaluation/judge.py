"""Distinct correctness and faithfulness judges."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from app.config import Settings
from app.evaluation.prompts import (
    CORRECTNESS_JUDGE_INSTRUCTIONS,
    FAITHFULNESS_JUDGE_INSTRUCTIONS,
)
from app.evaluation.schemas import (
    CorrectnessJudgement,
    EvalQuestion,
    FaithfulnessJudgement,
)
from app.llm.client import LLMClient
from app.llm.errors import LLMError


def judge_correctness(
    question: EvalQuestion,
    *,
    answer: str,
    status: str,
    settings: Settings,
    llm: LLMClient,
) -> CorrectnessJudgement:
    return llm.parse(
        model=settings.llm_judge_model,
        schema=CorrectnessJudgement,
        instructions=CORRECTNESS_JUDGE_INSTRUCTIONS,
        input_text=(
            f"Question:\n{question.question}\n\n"
            f"System status:\n{status}\n\n"
            f"Expected answer:\n{question.expected_answer}\n\n"
            f"Aliases:\n{question.answer_aliases}\n\n"
            f"System answer:\n{answer}"
        ),
    )


def judge_faithfulness(
    *,
    question_text: str,
    claims: list[dict[str, Any]],
    citations: list[dict[str, Any]],
    settings: Settings,
    llm: LLMClient,
) -> FaithfulnessJudgement:
    return llm.parse(
        model=settings.llm_judge_model,
        schema=FaithfulnessJudgement,
        instructions=FAITHFULNESS_JUDGE_INSTRUCTIONS,
        input_text=(
            f"Question:\n{question_text}\n\n"
            f"Claims:\n{claims}\n\n"
            f"Citations:\n{citations}"
        ),
    )


def safe_correctness(
    *args: Any, **kwargs: Any
) -> tuple[CorrectnessJudgement | None, str | None]:
    try:
        return judge_correctness(*args, **kwargs), None
    except (LLMError, ValidationError):
        return None, "judge_error"
    except Exception:
        return None, "judge_error"


def safe_faithfulness(
    *args: Any, **kwargs: Any
) -> tuple[FaithfulnessJudgement | None, str | None]:
    try:
        return judge_faithfulness(*args, **kwargs), None
    except (LLMError, ValidationError):
        return None, "judge_error"
    except Exception:
        return None, "judge_error"


def aggregate_correctness_judgements(
    judgements: list[CorrectnessJudgement],
) -> CorrectnessJudgement:
    """Majority vote; ties fail closed. Agreement is stored on the payload."""
    if not judgements:
        raise ValueError("Cannot aggregate empty correctness judgements")
    correct_votes = sum(1 for item in judgements if item.correct)
    complete_votes = sum(1 for item in judgements if item.complete)
    majority = len(judgements) / 2
    missing: list[str] = []
    seen_missing: set[str] = set()
    contradictions: list[str] = []
    seen_contradictions: set[str] = set()
    for item in judgements:
        for fact in item.missing_expected_facts:
            if fact not in seen_missing:
                seen_missing.add(fact)
                missing.append(fact)
        for fact in item.contradictions:
            if fact not in seen_contradictions:
                seen_contradictions.add(fact)
                contradictions.append(fact)
    correct = correct_votes > majority
    complete = complete_votes > majority
    agreement = (
        correct_votes / len(judgements)
        if correct
        else (len(judgements) - correct_votes) / len(judgements)
    )
    return CorrectnessJudgement(
        correct=correct,
        complete=complete,
        missing_expected_facts=missing,
        contradictions=contradictions,
        rationale=(
            f"majority_vote correct={correct_votes}/{len(judgements)} "
            f"complete={complete_votes}/{len(judgements)} "
            f"agreement={agreement:.4f}"
        ),
    )


def aggregate_faithfulness_judgements(
    judgements: list[FaithfulnessJudgement],
) -> FaithfulnessJudgement:
    """Majority vote per claim and overall faithful flag; ties fail closed."""
    if not judgements:
        raise ValueError("Cannot aggregate empty faithfulness judgements")
    faithful_votes = sum(1 for item in judgements if item.faithful)
    majority = len(judgements) / 2
    claim_ids: list[str] = []
    seen: set[str] = set()
    for item in judgements:
        for claim in item.claims:
            if claim.claim_id not in seen:
                seen.add(claim.claim_id)
                claim_ids.append(claim.claim_id)
    claims = []
    for claim_id in claim_ids:
        supported_votes = 0
        for item in judgements:
            match = next(
                (claim for claim in item.claims if claim.claim_id == claim_id),
                None,
            )
            if match is not None and match.supported:
                supported_votes += 1
        claims.append(
            {
                "claim_id": claim_id,
                "supported": supported_votes > majority,
            }
        )
    faithful = faithful_votes > majority
    agreement = (
        faithful_votes / len(judgements)
        if faithful
        else (len(judgements) - faithful_votes) / len(judgements)
    )
    return FaithfulnessJudgement.model_validate(
        {
            "faithful": faithful,
            "claims": claims,
            "rationale": (
                f"majority_vote faithful={faithful_votes}/{len(judgements)} "
                f"agreement={agreement:.4f}"
            ),
        }
    )
