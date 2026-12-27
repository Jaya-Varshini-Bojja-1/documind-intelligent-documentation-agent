"""Deterministic evaluation metrics and aggregation."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any
from uuid import UUID

from app.evaluation.locators import normalize_text
from app.evaluation.schemas import EvalQuestion


def score_item(
    question: EvalQuestion,
    item: dict[str, Any],
    *,
    resolved_gold: dict[str, UUID],
) -> dict[str, Any]:
    result = item.get("result") or {}
    status = result.get("status")
    answer = result.get("answer") or ""
    retrieved_ids = _chunk_ids(result.get("retrieved") or [])
    cited_ids = _chunk_ids(result.get("citations") or [])
    gold_ids = [
        resolved_gold[f"{question.id}:{index}"]
        for index, _locator in enumerate(question.expected_evidence)
        if f"{question.id}:{index}" in resolved_gold
    ]

    retrieval_recall = None
    if gold_ids:
        hits = sum(1 for chunk_id in gold_ids if str(chunk_id) in retrieved_ids)
        retrieval_recall = hits / len(gold_ids)

    citation_precision = None
    citation_recall = None
    citation_f1 = None
    if question.expected_behavior == "abstain" and not cited_ids:
        pass
    elif gold_ids:
        cited_hits = sum(1 for chunk_id in cited_ids if UUID(chunk_id) in set(gold_ids))
        citation_precision = None if not cited_ids else cited_hits / len(cited_ids)
        citation_recall = cited_hits / len(gold_ids)
        if citation_precision is None:
            citation_f1 = 0.0 if question.expected_behavior == "answer" else None
        elif citation_precision + citation_recall == 0:
            citation_f1 = 0.0
        else:
            citation_f1 = (2 * citation_precision * citation_recall) / (
                citation_precision + citation_recall
            )

    deterministic = _deterministic_checks(question, status, answer)
    return {
        "retrieval_recall": retrieval_recall,
        "citation_precision": citation_precision,
        "citation_recall": citation_recall,
        "citation_f1": citation_f1,
        "deterministic_pass": deterministic["deterministic_pass"],
        "must_include_pass": deterministic["must_include_pass"],
        "must_not_include_pass": deterministic["must_not_include_pass"],
        "alias_match": deterministic["alias_match"],
        "eligible_for_correctness_judge": deterministic["eligible_for_judge"],
        "hard_correctness_failure": deterministic["hard_failure"],
        "system_status": status,
        "partial_answer": status == "partial",
        "answered_fully": status == "answered",
        "latency_ms": item.get("latency_ms"),
        "rerank_failed": item.get("rerank_failed"),
        "rerank_status": item.get("rerank_status"),
        "rerank_latency_ms": item.get("rerank_latency_ms"),
    }


def apply_judge_scores(
    metrics: dict[str, Any],
    question: EvalQuestion,
    *,
    correctness: dict[str, Any] | None,
    faithfulness: dict[str, Any] | None,
    judge_error: str | None = None,
    correctness_judge_error: str | None = None,
    faithfulness_judge_error: str | None = None,
    published_claim_count: int | None = None,
) -> dict[str, Any]:
    updated = dict(metrics)
    correctness_error = correctness_judge_error or judge_error
    faithfulness_error = faithfulness_judge_error or judge_error
    if question.expected_behavior != "answer":
        expected_status = (
            "abstained"
            if question.expected_behavior == "abstain"
            else "clarification_required"
        )
        matched = metrics.get("system_status") == expected_status
        updated["judge_correct"] = None
        updated["judge_complete"] = None
        updated["correctness"] = 1.0 if matched else 0.0
        updated["faithfulness"] = None if matched else 0.0
        return updated

    if metrics.get("hard_correctness_failure"):
        updated["judge_correct"] = None
        updated["judge_complete"] = None
        updated["correctness"] = 0.0
    elif correctness_error or correctness is None:
        updated["judge_correct"] = None
        updated["judge_complete"] = None
        updated["correctness"] = None
        updated["correctness_judge_error"] = correctness_error or "judge_error"
        updated["judge_error"] = updated["correctness_judge_error"]
    else:
        updated["judge_correct"] = bool(correctness.get("correct"))
        updated["judge_complete"] = bool(correctness.get("complete"))
        updated["missing_expected_facts"] = correctness.get("missing_expected_facts")
        updated["correctness"] = 1.0 if correctness.get("correct") else 0.0

    no_published_claims = published_claim_count == 0 or (
        published_claim_count is None
        and metrics.get("system_status") in {"abstained", "clarification_required"}
    )
    if faithfulness_error:
        updated["faithfulness"] = None
        updated["faithfulness_judge_error"] = faithfulness_error
        if not updated.get("judge_error"):
            updated["judge_error"] = faithfulness_error
    elif no_published_claims:
        updated["faithfulness"] = 0.0
    elif faithfulness is None:
        updated["faithfulness"] = None
    else:
        claims = faithfulness.get("claims") or []
        if not claims:
            updated["faithfulness"] = 0.0
        else:
            supported = sum(1 for claim in claims if claim.get("supported"))
            updated["faithfulness"] = supported / len(claims)
    return updated


def abstention_counts(
    question: EvalQuestion, system_status: str | None
) -> dict[str, int]:
    expected_non_answer = question.expected_behavior in {"abstain", "clarify"}
    predicted_non_answer = system_status in {"abstained", "clarification_required"}
    return {
        "abstention_tp": int(expected_non_answer and predicted_non_answer),
        "abstention_fp": int((not expected_non_answer) and predicted_non_answer),
        "abstention_fn": int(expected_non_answer and not predicted_non_answer),
        "over_abstention": int((not expected_non_answer) and predicted_non_answer),
        "under_abstention": int(expected_non_answer and not predicted_non_answer),
    }


def aggregate_metrics(items: list[dict[str, Any]]) -> dict[str, Any]:
    def mean(key: str) -> dict[str, Any]:
        values = [item[key] for item in items if item.get(key) is not None]
        return {
            "mean": None if not values else sum(values) / len(values),
            "n_applicable": len(values),
        }

    tp = sum(item.get("abstention_tp", 0) for item in items)
    fp = sum(item.get("abstention_fp", 0) for item in items)
    fn = sum(item.get("abstention_fn", 0) for item in items)
    precision = None if tp + fp == 0 else tp / (tp + fp)
    recall = None if tp + fn == 0 else tp / (tp + fn)
    f1 = None
    if precision is not None and recall is not None and precision + recall:
        f1 = 2 * precision * recall / (precision + recall)

    answered = [item for item in items if item.get("answered_fully")]
    partial = [item for item in items if item.get("partial_answer")]
    completed = [item for item in items if item.get("item_status") == "ok"]
    failed = [item for item in items if item.get("item_status") != "ok"]

    def correctness_mean(rows: list[dict[str, Any]]) -> float | None:
        values = [
            row["correctness"] for row in rows if row.get("correctness") is not None
        ]
        return None if not values else sum(values) / len(values)

    failure_as_incorrect = []
    for item in items:
        value = item.get("correctness")
        if value is None:
            failure_as_incorrect.append(0.0)
        else:
            failure_as_incorrect.append(value)

    return {
        "retrieval_recall": mean("retrieval_recall"),
        "citation_f1": mean("citation_f1"),
        "faithfulness": mean("faithfulness"),
        "deterministic_pass_rate": mean("deterministic_numeric"),
        "judge_correctness": mean("judge_numeric"),
        "correctness_completed": correctness_mean(items),
        "correctness_failure_as_incorrect": (
            None
            if not failure_as_incorrect
            else sum(failure_as_incorrect) / len(failure_as_incorrect)
        ),
        "answered_count": len(answered),
        "answered_correctness": correctness_mean(answered),
        "partial_count": len(partial),
        "partial_correctness": correctness_mean(partial),
        "abstention_precision": precision,
        "abstention_recall": recall,
        "abstention_f1": f1,
        "over_abstention": sum(item.get("over_abstention", 0) for item in items),
        "under_abstention": sum(item.get("under_abstention", 0) for item in items),
        "latency_ms": mean("latency_ms"),
        "rerank_failures": sum(1 for item in items if item.get("rerank_failed")),
        "item_count": len(items),
        "failed_count": len(failed),
        "completed_count": len(completed),
    }


def _deterministic_checks(
    question: EvalQuestion, status: str | None, answer: str
) -> dict[str, Any]:
    if question.expected_behavior != "answer":
        return {
            "deterministic_pass": None,
            "must_include_pass": None,
            "must_not_include_pass": None,
            "alias_match": None,
            "eligible_for_judge": False,
            "hard_failure": False,
        }
    usable = status in {"answered", "partial"} and bool(answer.strip())
    normalized_answer = normalize_text(answer)
    must_include_pass = all(
        normalize_text(item) in normalized_answer for item in question.must_include
    )
    must_not_include_pass = all(
        normalize_text(item) not in normalized_answer
        for item in question.must_not_include
    )
    aliases = [question.expected_answer, *question.answer_aliases]
    alias_match = any(
        normalize_text(alias) and normalize_text(alias) in normalized_answer
        for alias in aliases
        if alias
    )
    hard_failure = (
        (not usable) or (not must_include_pass) or (not must_not_include_pass)
    )
    return {
        "deterministic_pass": (not hard_failure),
        "must_include_pass": must_include_pass if usable else False,
        "must_not_include_pass": must_not_include_pass if usable else False,
        "alias_match": alias_match if usable else False,
        "eligible_for_judge": usable and must_include_pass and must_not_include_pass,
        "hard_failure": hard_failure,
    }


def _chunk_ids(rows: Iterable[dict[str, Any]]) -> set[str]:
    ids: set[str] = set()
    for row in rows:
        chunk_id = row.get("chunk_id")
        if chunk_id:
            ids.add(str(chunk_id))
    return ids
