"""Evaluation run orchestration."""

from __future__ import annotations

import time
from typing import Any
from uuid import UUID

import psycopg

from app.config import Settings, get_settings
from app.db import pooled_connection
from app.evaluation.corpus import ensure_evaluation_collection, ingest_corpus
from app.evaluation.dataset import load_execution_questions, load_questions
from app.evaluation.errors import EvaluationError, SplitIsolationError
from app.evaluation.judge import (
    aggregate_correctness_judgements,
    aggregate_faithfulness_judgements,
    safe_correctness,
    safe_faithfulness,
)
from app.evaluation.metrics import (
    abstention_counts,
    aggregate_metrics,
    apply_judge_scores,
    score_item,
)
from app.evaluation.schemas import VariantName
from app.evaluation.snapshot import applied_schema_versions, build_snapshot
from app.evaluation.store import (
    create_run,
    finish_run,
    insert_item,
    insert_judgement,
    insert_metrics,
    list_locator_resolutions,
)
from app.evaluation.timeout import QuestionTimeoutError, run_question_with_timeout
from app.evaluation.usage import (
    UsageRecorder,
    apply_costs,
    observe_embeddings,
    observe_llm,
    summarize_usage,
)
from app.evaluation.variants import run_variant
from app.ingest.embeddings import EmbeddingsClient
from app.llm.client import LLMClient

ALLOWED_VARIANTS: tuple[VariantName, ...] = ("A", "B", "C", "D", "E")


def run_evaluation(
    *,
    split: str = "dev",
    confirm_held_out: bool = False,
    variants: list[str] | None = None,
    judge_repeats: int = 1,
    settings: Settings | None = None,
    llm: LLMClient | None = None,
    embeddings: EmbeddingsClient | None = None,
    connection: psycopg.Connection | None = None,
    ingest: bool = True,
) -> dict[str, Any]:
    resolved = settings if settings is not None else get_settings()
    if split not in {"dev", "test"}:
        raise SplitIsolationError("split must be dev or test")
    if split == "test" and not confirm_held_out:
        raise SplitIsolationError(
            "Held-out test execution requires --split test and --confirm-held-out"
        )
    if judge_repeats < 1:
        raise EvaluationError("judge_repeats must be a positive integer")
    selected = _normalize_variants(variants)
    isolated = llm is None and embeddings is None and connection is None
    if ingest:
        ingest_corpus(
            settings=resolved,
            embeddings=embeddings,
            connection=connection,
        )
    collection = ensure_evaluation_collection(connection=connection)
    execution = load_execution_questions(
        split=split,  # type: ignore[arg-type]
        confirm_held_out=confirm_held_out,
        settings=resolved,
    )
    scoring = {
        item.id: item
        for item in load_questions(
            split=split,  # type: ignore[arg-type]
            confirm_held_out=confirm_held_out,
            settings=resolved,
        )
    }
    recorder = UsageRecorder()
    resolved_llm = llm or LLMClient.from_settings(
        resolved, usage_recorder=recorder.callback()
    )
    resolved_embeddings = embeddings or EmbeddingsClient.from_settings(
        resolved, usage_recorder=recorder.callback()
    )
    if not isolated:
        resolved_llm = observe_llm(resolved_llm, recorder)
        resolved_embeddings = observe_embeddings(resolved_embeddings, recorder)
    timeout_enforcement = "process_isolation" if isolated else "injected_inprocess"
    schema_versions = _schema_versions(connection)
    snapshot = build_snapshot(
        resolved,
        split=split,
        variants=selected,
        collection_id=str(collection.id),
        judge_repeats=judge_repeats,
        schema_versions=schema_versions,
        timeout_enforcement=timeout_enforcement,
    )
    run_id = create_run(
        split=split,
        held_out=split == "test",
        collection_id=collection.id,
        snapshot=snapshot,
        connection=connection,
    )
    recorded_items = 0
    intended_items = len(selected) * len(execution)
    try:
        resolutions = {
            (row["question_id"], _locator_key(row["locator"])): row["chunk_id"]
            for row in list_locator_resolutions(collection.id, connection=connection)
        }
        scored_by_variant: dict[str, list[dict[str, Any]]] = {
            name: [] for name in selected
        }

        for variant in selected:
            for execution_question in execution:
                start_events = len(recorder.events)
                question = scoring[execution_question.id]
                deadline = time.perf_counter() + resolved.eval_question_timeout_seconds
                item, judge_bundle = _execute_question(
                    variant,  # type: ignore[arg-type]
                    execution_question,
                    question,
                    collection_id=collection.id,
                    settings=resolved,
                    isolated=isolated,
                    llm=resolved_llm,
                    embeddings=resolved_embeddings,
                    connection=connection,
                    recorder=recorder,
                    judge_repeats=judge_repeats,
                    deadline=deadline,
                )
                gold_map = _gold_map(question, resolutions)
                metrics = score_item(question, item, resolved_gold=gold_map)
                metrics.update(
                    abstention_counts(question, metrics.get("system_status"))
                )
                result = item.get("result") or {}
                published_claims = list(result.get("claims") or [])
                correctness_payload = None
                faithfulness_payload = None
                correctness_judge_error = None
                faithfulness_judge_error = None
                if item["status"] == "ok":
                    correctness_payload, correctness_judge_error = _persist_correctness(
                        judge_bundle.get("correctness_repeats") or [],
                        judge_bundle.get("correctness_error"),
                        run_id=run_id,
                        question_id=question.id,
                        variant=variant,
                        connection=connection,
                    )
                    faithfulness_payload, faithfulness_judge_error = (
                        _persist_faithfulness(
                            judge_bundle.get("faithfulness_repeats") or [],
                            judge_bundle.get("faithfulness_error"),
                            run_id=run_id,
                            question_id=question.id,
                            variant=variant,
                            connection=connection,
                        )
                    )
                metrics = apply_judge_scores(
                    metrics,
                    question,
                    correctness=correctness_payload,
                    faithfulness=faithfulness_payload,
                    correctness_judge_error=correctness_judge_error,
                    faithfulness_judge_error=faithfulness_judge_error,
                    published_claim_count=len(published_claims),
                )
                if (correctness_judge_error or faithfulness_judge_error) and item[
                    "status"
                ] == "ok":
                    item["status"] = "judge_error"
                metrics["item_status"] = item["status"]
                metrics["deterministic_numeric"] = (
                    None
                    if metrics.get("deterministic_pass") is None
                    else (1.0 if metrics["deterministic_pass"] else 0.0)
                )
                metrics["judge_numeric"] = (
                    None
                    if metrics.get("judge_correct") is None
                    else (1.0 if metrics["judge_correct"] else 0.0)
                )
                usage_slice = recorder.events[start_events:]
                apply_costs(usage_slice, resolved)
                usage_summary = summarize_usage(usage_slice)
                item["usage"] = usage_summary
                item["held_out"] = split == "test"
                insert_item(
                    run_id,
                    question_id=question.id,
                    variant=variant,
                    status=item["status"],
                    result=item,
                    connection=connection,
                )
                insert_metrics(
                    run_id,
                    question_id=question.id,
                    variant=variant,
                    scope="item",
                    metrics=metrics,
                    connection=connection,
                )
                scored_by_variant[variant].append(metrics)
                recorded_items += 1

        summary: dict[str, Any] = {
            "run_id": str(run_id),
            "split": split,
            "held_out": split == "test",
            "label": "HELD-OUT TEST" if split == "test" else "DEVELOPMENT",
            "variants": {},
        }
        for variant, rows in scored_by_variant.items():
            aggregate = aggregate_metrics(rows)
            insert_metrics(
                run_id,
                variant=variant,
                scope="aggregate",
                metrics=aggregate,
                connection=connection,
            )
            summary["variants"][variant] = aggregate
        apply_costs(recorder.events, resolved)
        summary["usage"] = summarize_usage(recorder.events)
        finish_run(run_id, status="completed", summary=summary, connection=connection)
        return summary
    except Exception:
        finish_run(
            run_id,
            status="failed",
            summary={
                "run_id": str(run_id),
                "status": "failed",
                "recorded_items": recorded_items,
                "intended_items": intended_items,
                "error_code": "orchestration_error",
            },
            connection=connection,
        )
        raise


def tune_check(
    *,
    split: str | None = None,
    run_held_out: bool | None = None,
    metrics_source: str | None = None,
) -> None:
    if split == "test" or run_held_out or metrics_source == "test":
        raise SplitIsolationError(
            "tune-check rejects configuration selection that uses held-out test results"
        )


def _execute_question(
    variant: VariantName,
    execution_question: Any,
    scoring_question: Any,
    *,
    collection_id: UUID,
    settings: Settings,
    isolated: bool,
    llm: Any,
    embeddings: Any,
    connection: psycopg.Connection | None,
    recorder: UsageRecorder,
    judge_repeats: int,
    deadline: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    remaining = deadline - time.perf_counter()
    if remaining <= 0:
        return _timeout_item(execution_question, variant, collection_id, settings), {}
    try:
        if isolated:
            payload = run_question_with_timeout(
                variant,
                execution_question,
                scoring_question,
                collection_id=collection_id,
                settings=settings,
                timeout_seconds=remaining,
                judge_repeats=judge_repeats,
                recorder=recorder,
            )
            return payload["item"], payload
        item = run_variant(
            variant,
            execution_question,
            collection_id=collection_id,
            settings=settings,
            llm=llm,
            embeddings=embeddings,
            connection=connection,
        )
        if time.perf_counter() > deadline:
            return (
                _timeout_item(execution_question, variant, collection_id, settings),
                {},
            )
        metrics = score_item(scoring_question, item, resolved_gold={})
        bundle = _run_injected_judges(
            scoring_question,
            item,
            metrics,
            settings=settings,
            llm=llm,
            judge_repeats=judge_repeats,
            deadline=deadline,
        )
        if bundle.get("timed_out"):
            return (
                _timeout_item(execution_question, variant, collection_id, settings),
                {},
            )
        return item, bundle
    except QuestionTimeoutError:
        return _timeout_item(execution_question, variant, collection_id, settings), {}
    except Exception:
        return (
            {
                "question_id": execution_question.id,
                "variant": variant,
                "status": "invalid_output",
                "error_code": "execution_error",
                "latency_ms": None,
                "result": {
                    "request_id": None,
                    "collection_id": str(collection_id),
                    "status": "abstained",
                    "answer": None,
                    "clarification_question": None,
                    "abstention_reason": "evaluation_error",
                    "claims": [],
                    "citations": [],
                    "retrieved": [],
                    "trace": None,
                },
            },
            {},
        )


def _run_injected_judges(
    question: Any,
    item: dict[str, Any],
    metrics: dict[str, Any],
    *,
    settings: Settings,
    llm: Any,
    judge_repeats: int,
    deadline: float,
) -> dict[str, Any]:
    result = item.get("result") or {}
    bundle: dict[str, Any] = {
        "correctness_repeats": [],
        "faithfulness_repeats": [],
        "correctness_error": None,
        "faithfulness_error": None,
        "timed_out": False,
    }
    if item.get("status") != "ok":
        return bundle
    if metrics.get("eligible_for_correctness_judge"):
        repeats, error, timed_out = _repeat_correctness(
            question,
            answer=result.get("answer") or "",
            status=result.get("status") or "",
            settings=settings,
            llm=llm,
            repeats=judge_repeats,
            deadline=deadline,
        )
        bundle["correctness_repeats"] = repeats
        bundle["correctness_error"] = error
        if timed_out:
            bundle["timed_out"] = True
            return bundle
    claims = list(result.get("claims") or [])
    if claims:
        repeats, error, timed_out = _repeat_faithfulness(
            question_text=question.question,
            claims=claims,
            citations=result.get("citations") or [],
            settings=settings,
            llm=llm,
            repeats=judge_repeats,
            deadline=deadline,
        )
        bundle["faithfulness_repeats"] = repeats
        bundle["faithfulness_error"] = error
        if timed_out:
            bundle["timed_out"] = True
    return bundle


def _timeout_item(
    execution_question: Any,
    variant: str,
    collection_id: UUID,
    settings: Settings,
) -> dict[str, Any]:
    return {
        "question_id": execution_question.id,
        "variant": variant,
        "status": "timeout",
        "error_code": "question_timeout",
        "latency_ms": int(settings.eval_question_timeout_seconds * 1000),
        "result": {
            "request_id": None,
            "collection_id": str(collection_id),
            "status": "abstained",
            "answer": None,
            "clarification_question": None,
            "abstention_reason": "evaluation_error",
            "claims": [],
            "citations": [],
            "retrieved": [],
            "trace": None,
        },
    }


def _repeat_correctness(
    question: Any,
    *,
    answer: str,
    status: str,
    settings: Settings,
    llm: Any,
    repeats: int,
    deadline: float,
) -> tuple[list[dict[str, Any]], str | None, bool]:
    completed = []
    rows: list[dict[str, Any]] = []
    error = None
    for repeat_index in range(repeats):
        if time.perf_counter() > deadline:
            return rows, error, True
        try:
            judgement, judge_error = safe_correctness(
                question,
                answer=answer,
                status=status,
                settings=settings,
                llm=llm,
            )
        except Exception:
            judgement, judge_error = None, "correctness_judge_error"
        if time.perf_counter() > deadline:
            return rows, error, True
        if judge_error or judgement is None:
            error = "correctness_judge_error"
            rows.append(
                {"repeat_index": repeat_index, "error": "correctness_judge_error"}
            )
            continue
        payload = judgement.model_dump()
        payload["repeat_index"] = repeat_index
        rows.append(payload)
        completed.append(judgement)
    if error or len(completed) != repeats:
        return rows, error or "correctness_judge_error", False
    aggregated = aggregate_correctness_judgements(completed)
    payload = aggregated.model_dump()
    payload["repeat_count"] = repeats
    payload["aggregation"] = "majority_vote_fail_closed_ties"
    rows.append({"aggregate": payload})
    return rows, None, False


def _repeat_faithfulness(
    *,
    question_text: str,
    claims: list[dict[str, Any]],
    citations: list[dict[str, Any]],
    settings: Settings,
    llm: Any,
    repeats: int,
    deadline: float,
) -> tuple[list[dict[str, Any]], str | None, bool]:
    completed = []
    rows: list[dict[str, Any]] = []
    error = None
    for repeat_index in range(repeats):
        if time.perf_counter() > deadline:
            return rows, error, True
        try:
            judgement, judge_error = safe_faithfulness(
                question_text=question_text,
                claims=claims,
                citations=citations,
                settings=settings,
                llm=llm,
            )
        except Exception:
            judgement, judge_error = None, "faithfulness_judge_error"
        if time.perf_counter() > deadline:
            return rows, error, True
        if judge_error or judgement is None:
            error = "faithfulness_judge_error"
            rows.append(
                {"repeat_index": repeat_index, "error": "faithfulness_judge_error"}
            )
            continue
        payload = judgement.model_dump()
        payload["repeat_index"] = repeat_index
        rows.append(payload)
        completed.append(judgement)
    if error or len(completed) != repeats:
        return rows, error or "faithfulness_judge_error", False
    aggregated = aggregate_faithfulness_judgements(completed)
    payload = aggregated.model_dump()
    payload["repeat_count"] = repeats
    payload["aggregation"] = "majority_vote_fail_closed_ties"
    rows.append({"aggregate": payload})
    return rows, None, False


def _persist_correctness(
    rows: list[dict[str, Any]],
    error: str | None,
    *,
    run_id: UUID,
    question_id: str,
    variant: str,
    connection: psycopg.Connection | None,
) -> tuple[dict[str, Any] | None, str | None]:
    aggregate = None
    for row in rows:
        if "aggregate" in row:
            aggregate = row["aggregate"]
            continue
        insert_judgement(
            run_id,
            question_id=question_id,
            variant=variant,
            kind="correctness",
            payload=row,
            connection=connection,
        )
    if error:
        return None, error
    return aggregate, None


def _persist_faithfulness(
    rows: list[dict[str, Any]],
    error: str | None,
    *,
    run_id: UUID,
    question_id: str,
    variant: str,
    connection: psycopg.Connection | None,
) -> tuple[dict[str, Any] | None, str | None]:
    aggregate = None
    for row in rows:
        if "aggregate" in row:
            aggregate = row["aggregate"]
            continue
        insert_judgement(
            run_id,
            question_id=question_id,
            variant=variant,
            kind="faithfulness",
            payload=row,
            connection=connection,
        )
    if error:
        return None, error
    return aggregate, None


def _normalize_variants(variants: list[str] | None) -> list[str]:
    selected: list[str] = list(variants) if variants else [*ALLOWED_VARIANTS]
    unknown = [item for item in selected if item not in ALLOWED_VARIANTS]
    if unknown:
        raise EvaluationError(f"Unknown variants: {unknown}")
    if len(selected) != len(set(selected)):
        raise EvaluationError("Duplicate variants are not allowed")
    return selected


def _gold_map(
    question: Any, resolutions: dict[tuple[str, str], UUID]
) -> dict[str, UUID]:
    mapping: dict[str, UUID] = {}
    for index, locator in enumerate(question.expected_evidence):
        key = (question.id, _locator_key(locator.model_dump()))
        chunk_id = resolutions.get(key)
        if chunk_id is not None:
            mapping[f"{question.id}:{index}"] = chunk_id
    return mapping


def _locator_key(locator: dict[str, Any]) -> str:
    items = sorted(
        (key, str(value)) for key, value in locator.items() if value is not None
    )
    return "|".join(f"{key}={value}" for key, value in items)


def _schema_versions(connection: psycopg.Connection | None) -> list[str]:
    if connection is not None:
        return applied_schema_versions(connection)
    with pooled_connection() as owned:
        return applied_schema_versions(owned)
