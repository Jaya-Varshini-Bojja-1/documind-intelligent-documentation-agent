from __future__ import annotations

from uuid import UUID

from app.evaluation.metrics import aggregate_metrics, apply_judge_scores, score_item
from app.evaluation.schemas import EvalQuestion, GoldLocator
from app.evaluation.usage import UsageEvent, estimate_cost, summarize_usage

from tests.helpers_ask import make_settings

GOLD = UUID("00000000-0000-0000-0000-0000000000aa")


def _question(**overrides: object) -> EvalQuestion:
    payload = {
        "id": "dev-001",
        "split": "dev",
        "category": "factual",
        "question": "How long do access tokens last?",
        "expected_behavior": "answer",
        "expected_answer": "Access tokens expire after 900 seconds.",
        "answer_aliases": ["900 seconds"],
        "must_include": ["900"],
        "must_not_include": ["604800"],
        "expected_evidence": [
            GoldLocator(
                filename="nimbus-authentication.md",
                excerpt="Access tokens expire after 900 seconds.",
            )
        ],
    }
    payload.update(overrides)
    return EvalQuestion.model_validate(payload)


def test_must_include_failure_is_hard_and_skips_judge() -> None:
    question = _question()
    item = {
        "latency_ms": 12,
        "result": {
            "status": "answered",
            "answer": "Access tokens expire quickly.",
            "retrieved": [{"chunk_id": str(GOLD)}],
            "citations": [{"chunk_id": str(GOLD)}],
        },
    }
    metrics = score_item(question, item, resolved_gold={"dev-001:0": GOLD})
    assert metrics["hard_correctness_failure"] is True
    assert metrics["eligible_for_correctness_judge"] is False
    scored = apply_judge_scores(
        metrics,
        question,
        correctness={"correct": True, "complete": True},
        faithfulness=None,
        judge_error=None,
    )
    assert scored["correctness"] == 0.0
    assert scored["judge_correct"] is None


def test_partial_answer_remains_eligible_for_judge() -> None:
    question = _question()
    item = {
        "latency_ms": 9,
        "result": {
            "status": "partial",
            "answer": "Access tokens expire after 900 seconds.",
            "retrieved": [{"chunk_id": str(GOLD)}],
            "citations": [{"chunk_id": str(GOLD)}],
        },
    }
    metrics = score_item(question, item, resolved_gold={"dev-001:0": GOLD})
    assert metrics["partial_answer"] is True
    assert metrics["eligible_for_correctness_judge"] is True
    assert metrics["hard_correctness_failure"] is False
    scored = apply_judge_scores(
        metrics,
        question,
        correctness={"correct": True, "complete": False, "missing_expected_facts": []},
        faithfulness={
            "faithful": True,
            "claims": [{"claim_id": "K1", "supported": True}],
        },
        judge_error=None,
    )
    assert scored["correctness"] == 1.0
    assert scored["judge_complete"] is False


def test_cost_is_null_when_tokens_or_prices_missing(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    event = UsageEvent(
        kind="llm",
        purpose="generate",
        model="answer-model",
        input_tokens=None,
        output_tokens=10,
        total_tokens=None,
        latency_ms=5,
    )
    assert estimate_cost(event, settings) is None
    settings = settings.model_copy(
        update={
            "eval_price_answer_input_per_million": 1.0,
            "eval_price_answer_output_per_million": 2.0,
        }
    )
    event.input_tokens = 1000
    event.output_tokens = 500
    cost = estimate_cost(event, settings)
    assert cost == (1000 / 1_000_000) * 1.0 + (500 / 1_000_000) * 2.0
    summary = summarize_usage([event])
    assert summary["by_purpose"]["generate"]["input_tokens"] == 1000


def _scored_answer_metrics(status: str, claims: list[dict[str, object]]) -> dict:
    question = _question()
    item = {
        "latency_ms": 5,
        "result": {
            "status": status,
            "answer": "Access tokens expire after 900 seconds."
            if status in {"answered", "partial"}
            else None,
            "retrieved": [{"chunk_id": str(GOLD)}],
            "citations": [{"chunk_id": str(GOLD)}] if claims else [],
            "claims": claims,
        },
    }
    return score_item(question, item, resolved_gold={"dev-001:0": GOLD})


def test_faithfulness_is_zero_when_expected_answer_has_no_claims() -> None:
    question = _question()
    for status in ("answered", "partial", "abstained", "clarification_required"):
        metrics = _scored_answer_metrics(status, [])
        scored = apply_judge_scores(
            metrics,
            question,
            correctness={"correct": True, "complete": True},
            faithfulness=None,
            published_claim_count=0,
        )
        assert scored["faithfulness"] == 0.0


def test_faithfulness_is_null_for_matched_expected_abstention() -> None:
    question = _question(
        expected_behavior="abstain",
        expected_answer="",
        must_include=[],
        expected_evidence=[],
    )
    metrics = {
        "system_status": "abstained",
        "hard_correctness_failure": False,
    }
    scored = apply_judge_scores(
        metrics,
        question,
        correctness=None,
        faithfulness=None,
        published_claim_count=0,
    )
    assert scored["faithfulness"] is None
    assert scored["correctness"] == 1.0


def test_faithfulness_is_null_for_matched_expected_clarification() -> None:
    question = _question(
        expected_behavior="clarify",
        expected_answer="",
        must_include=[],
        expected_evidence=[],
    )
    scored = apply_judge_scores(
        {"system_status": "clarification_required", "hard_correctness_failure": False},
        question,
        correctness=None,
        faithfulness=None,
        published_claim_count=0,
    )
    assert scored["faithfulness"] is None


def test_judge_errors_are_independent_and_do_not_pass() -> None:
    question = _question()
    metrics = _scored_answer_metrics(
        "answered",
        [{"claim_id": "K1", "supported": True}],
    )
    scored = apply_judge_scores(
        metrics,
        question,
        correctness={"correct": True, "complete": True, "missing_expected_facts": []},
        faithfulness=None,
        correctness_judge_error=None,
        faithfulness_judge_error="faithfulness_judge_error",
        published_claim_count=1,
    )
    assert scored["correctness"] == 1.0
    assert scored["faithfulness"] is None
    assert scored["faithfulness_judge_error"] == "faithfulness_judge_error"

    scored = apply_judge_scores(
        metrics,
        question,
        correctness=None,
        faithfulness={
            "faithful": True,
            "claims": [{"claim_id": "K1", "supported": True}],
        },
        correctness_judge_error="correctness_judge_error",
        faithfulness_judge_error=None,
        published_claim_count=1,
    )
    assert scored["correctness"] is None
    assert scored["faithfulness"] == 1.0
    assert scored["correctness_judge_error"] == "correctness_judge_error"


def test_completed_only_correctness_survives_faithfulness_failure() -> None:
    items = [
        {
            "item_status": "judge_error",
            "correctness": 1.0,
            "faithfulness": None,
            "faithfulness_judge_error": "faithfulness_judge_error",
            "answered_fully": True,
            "partial_answer": False,
        },
        {
            "item_status": "ok",
            "correctness": 0.0,
            "faithfulness": 1.0,
            "answered_fully": True,
            "partial_answer": False,
        },
    ]
    aggregate = aggregate_metrics(items)
    assert aggregate["correctness_completed"] == 0.5
    assert aggregate["faithfulness"]["mean"] == 1.0
    assert aggregate["faithfulness"]["n_applicable"] == 1
    assert aggregate["correctness_failure_as_incorrect"] == 0.5


def test_completed_only_faithfulness_survives_correctness_failure() -> None:
    items = [
        {
            "item_status": "judge_error",
            "correctness": None,
            "correctness_judge_error": "correctness_judge_error",
            "faithfulness": 1.0,
            "answered_fully": True,
            "partial_answer": False,
        },
        {
            "item_status": "timeout",
            "correctness": None,
            "faithfulness": None,
            "answered_fully": False,
            "partial_answer": False,
        },
    ]
    aggregate = aggregate_metrics(items)
    assert aggregate["correctness_completed"] is None
    assert aggregate["faithfulness"]["mean"] == 1.0
    assert aggregate["faithfulness"]["n_applicable"] == 1
    assert aggregate["correctness_failure_as_incorrect"] == 0.0


def test_aggregate_metrics_populate_deterministic_and_judge_rates() -> None:
    items = [
        {
            "item_status": "ok",
            "deterministic_numeric": 1.0,
            "judge_numeric": 1.0,
            "correctness": 1.0,
            "answered_fully": True,
            "partial_answer": False,
        },
        {
            "item_status": "ok",
            "deterministic_numeric": 0.0,
            "judge_numeric": 0.0,
            "correctness": 0.0,
            "answered_fully": True,
            "partial_answer": False,
        },
    ]
    aggregate = aggregate_metrics(items)
    assert aggregate["deterministic_pass_rate"]["mean"] == 0.5
    assert aggregate["deterministic_pass_rate"]["n_applicable"] == 2
    assert aggregate["judge_correctness"]["mean"] == 0.5
    assert aggregate["judge_correctness"]["n_applicable"] == 2
