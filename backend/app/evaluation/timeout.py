"""Bounded per-question execution with process isolation."""

from __future__ import annotations

import multiprocessing
import time
from collections.abc import Callable
from multiprocessing.process import BaseProcess
from queue import Empty
from typing import Any
from uuid import UUID

from app.config import Settings
from app.evaluation.judge import (
    aggregate_correctness_judgements,
    aggregate_faithfulness_judgements,
    safe_correctness,
    safe_faithfulness,
)
from app.evaluation.metrics import score_item
from app.evaluation.schemas import EvalQuestion, ExecutionQuestion, VariantName
from app.evaluation.usage import UsageRecorder
from app.evaluation.variants import run_variant
from app.ingest.embeddings import EmbeddingsClient
from app.llm.client import LLMClient

PROCESS_STOP_GRACE_SECONDS = 0.2
QUEUE_POLL_SECONDS = 0.05


class QuestionTimeoutError(Exception):
    """Raised when a question exceeds EVAL_QUESTION_TIMEOUT_SECONDS."""


def sleep_then_return(seconds: float) -> str:
    """Pickleable helper used by timeout regression tests."""
    time.sleep(seconds)
    return "completed"


def put_result_and_exit(queue: Any) -> None:
    """Test worker that writes a result and exits immediately."""
    queue.put({"ok": True, "result": "completed"})


def emit_usage_then_sleep(queue: Any, seconds: float) -> None:
    """Test worker that reports one usage event and then blocks."""
    queue.put(
        {
            "type": "usage",
            "event": {
                "kind": "llm",
                "purpose": "generate",
                "model": "answer-model",
                "input_tokens": 3,
                "output_tokens": 1,
                "total_tokens": 4,
                "latency_ms": 1,
                "cost_usd": None,
            },
        }
    )
    time.sleep(seconds)
    queue.put({"ok": True, "result": "completed"})


def run_callable_with_timeout(
    target: Callable[[], Any],
    *,
    timeout_seconds: float,
) -> Any:
    """Run a pickleable callable in a child process and stop it on timeout."""
    deadline = time.perf_counter() + timeout_seconds
    context = multiprocessing.get_context("spawn")
    queue: multiprocessing.Queue[Any] = context.Queue()
    process = context.Process(target=_callable_worker, args=(target, queue))
    process.start()
    try:
        payload = _await_result(process, queue, deadline, recorder=None)
    finally:
        if process.is_alive():
            _stop_process(process)
    if not payload.get("ok"):
        raise RuntimeError("execution_error")
    return payload.get("result")


def run_question_with_timeout(
    variant: VariantName,
    question: ExecutionQuestion,
    scoring_question: EvalQuestion,
    *,
    collection_id: UUID,
    settings: Settings,
    timeout_seconds: float,
    judge_repeats: int,
    recorder: UsageRecorder | None = None,
) -> dict[str, Any]:
    """Run variant execution and judges in one isolated child process."""
    deadline = time.perf_counter() + timeout_seconds
    context = multiprocessing.get_context("spawn")
    queue: multiprocessing.Queue[Any] = context.Queue()
    process = context.Process(
        target=_question_worker,
        args=(
            {
                "variant": variant,
                "question": question.model_dump(),
                "scoring_question": scoring_question.model_dump(),
                "collection_id": str(collection_id),
                "settings": settings.model_dump(mode="json"),
                "judge_repeats": judge_repeats,
            },
            queue,
        ),
    )
    process.start()
    try:
        payload = _await_result(process, queue, deadline, recorder=recorder)
    finally:
        if process.is_alive():
            _stop_process(process)
    if not payload.get("ok"):
        raise RuntimeError("execution_error")
    return payload


def run_variant_with_timeout(
    variant: VariantName,
    question: ExecutionQuestion,
    *,
    collection_id: UUID,
    settings: Settings,
    timeout_seconds: float,
    llm: LLMClient | None = None,
    embeddings: EmbeddingsClient | None = None,
    connection: Any = None,
    recorder: UsageRecorder | None = None,
) -> dict[str, Any]:
    """Execute one variant under a wall-clock timeout.

    Production CLI execution uses process isolation. Injected test doubles stay
    in-process on the caller thread; Python cannot safely kill a worker thread.
    """
    if llm is None and embeddings is None and connection is None:
        deadline = time.perf_counter() + timeout_seconds
        context = multiprocessing.get_context("spawn")
        queue: multiprocessing.Queue[Any] = context.Queue()
        process = context.Process(
            target=_variant_worker,
            args=(
                {
                    "variant": variant,
                    "question": question.model_dump(),
                    "collection_id": str(collection_id),
                    "settings": settings.model_dump(mode="json"),
                },
                queue,
            ),
        )
        process.start()
        try:
            payload = _await_result(process, queue, deadline, recorder=recorder)
        finally:
            if process.is_alive():
                _stop_process(process)
        if not payload.get("ok"):
            raise RuntimeError("execution_error")
        return payload["item"]
    return run_variant(
        variant,
        question,
        collection_id=collection_id,
        settings=settings,
        llm=llm,  # type: ignore[arg-type]
        embeddings=embeddings,  # type: ignore[arg-type]
        connection=connection,
    )


def _await_result(
    process: BaseProcess,
    queue: Any,
    deadline: float,
    recorder: UsageRecorder | None,
) -> dict[str, Any]:
    result: dict[str, Any] | None = None
    while result is None:
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            _stop_process(process)
            _drain_queue(queue, recorder)
            raise QuestionTimeoutError("question_timeout")
        try:
            message = queue.get(timeout=min(QUEUE_POLL_SECONDS, remaining))
        except Empty:
            if not process.is_alive():
                message = _get_nowait(queue)
                if message is None:
                    _drain_queue(queue, recorder)
                    raise RuntimeError("execution_error") from None
            else:
                continue
        if not isinstance(message, dict):
            continue
        if message.get("type") == "usage":
            if recorder is not None and isinstance(message.get("event"), dict):
                recorder.extend_from_snapshot([message["event"]])
            continue
        result = message
    remaining = deadline - time.perf_counter()
    process.join(max(0.0, remaining))
    if process.is_alive():
        _stop_process(process)
    _drain_queue(queue, recorder)
    return result


def _callable_worker(target: Callable[[], Any], queue: Any) -> None:
    try:
        queue.put({"ok": True, "result": target()})
    except Exception:
        queue.put({"ok": False, "error_code": "execution_error"})


def _variant_worker(payload: dict[str, Any], queue: Any) -> None:
    recorder = _queue_recorder(queue)
    try:
        settings = Settings.model_validate(payload["settings"])
        llm = LLMClient.from_settings(settings, usage_recorder=recorder.callback())
        embeddings = EmbeddingsClient.from_settings(
            settings, usage_recorder=recorder.callback()
        )
        item = run_variant(
            payload["variant"],
            ExecutionQuestion.model_validate(payload["question"]),
            collection_id=UUID(payload["collection_id"]),
            settings=settings,
            llm=llm,
            embeddings=embeddings,
            connection=None,
        )
        queue.put({"ok": True, "item": item})
    except Exception:
        queue.put({"ok": False, "error_code": "execution_error"})


def _question_worker(payload: dict[str, Any], queue: Any) -> None:
    recorder = _queue_recorder(queue)
    try:
        settings = Settings.model_validate(payload["settings"])
        llm = LLMClient.from_settings(settings, usage_recorder=recorder.callback())
        embeddings = EmbeddingsClient.from_settings(
            settings, usage_recorder=recorder.callback()
        )
        item = run_variant(
            payload["variant"],
            ExecutionQuestion.model_validate(payload["question"]),
            collection_id=UUID(payload["collection_id"]),
            settings=settings,
            llm=llm,
            embeddings=embeddings,
            connection=None,
        )
        scoring = EvalQuestion.model_validate(payload["scoring_question"])
        result = item.get("result") or {}
        eligibility = score_item(scoring, item, resolved_gold={})
        correctness_repeats: list[dict[str, Any]] = []
        faithfulness_repeats: list[dict[str, Any]] = []
        correctness_error = None
        faithfulness_error = None
        if item.get("status") == "ok" and eligibility.get(
            "eligible_for_correctness_judge"
        ):
            correctness_repeats, correctness_error = _run_correctness_repeats(
                scoring,
                answer=result.get("answer") or "",
                status=result.get("status") or "",
                settings=settings,
                llm=llm,
                repeats=int(payload["judge_repeats"]),
            )
        claims = list(result.get("claims") or [])
        if item.get("status") == "ok" and claims:
            faithfulness_repeats, faithfulness_error = _run_faithfulness_repeats(
                question_text=scoring.question,
                claims=claims,
                citations=result.get("citations") or [],
                settings=settings,
                llm=llm,
                repeats=int(payload["judge_repeats"]),
            )
        queue.put(
            {
                "ok": True,
                "item": item,
                "correctness_repeats": correctness_repeats,
                "faithfulness_repeats": faithfulness_repeats,
                "correctness_error": correctness_error,
                "faithfulness_error": faithfulness_error,
            }
        )
    except Exception:
        queue.put({"ok": False, "error_code": "execution_error"})


def _run_correctness_repeats(
    question: EvalQuestion,
    *,
    answer: str,
    status: str,
    settings: Settings,
    llm: LLMClient,
    repeats: int,
) -> tuple[list[dict[str, Any]], str | None]:
    completed = []
    rows: list[dict[str, Any]] = []
    error = None
    for repeat_index in range(repeats):
        judgement, judge_error = safe_correctness(
            question,
            answer=answer,
            status=status,
            settings=settings,
            llm=llm,
        )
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
        return rows, error or "correctness_judge_error"
    aggregated = aggregate_correctness_judgements(completed).model_dump()
    aggregated["repeat_count"] = repeats
    aggregated["aggregation"] = "majority_vote_fail_closed_ties"
    rows.append({"aggregate": aggregated})
    return rows, None


def _run_faithfulness_repeats(
    *,
    question_text: str,
    claims: list[dict[str, Any]],
    citations: list[dict[str, Any]],
    settings: Settings,
    llm: LLMClient,
    repeats: int,
) -> tuple[list[dict[str, Any]], str | None]:
    completed = []
    rows: list[dict[str, Any]] = []
    error = None
    for repeat_index in range(repeats):
        judgement, judge_error = safe_faithfulness(
            question_text=question_text,
            claims=claims,
            citations=citations,
            settings=settings,
            llm=llm,
        )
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
        return rows, error or "faithfulness_judge_error"
    aggregated = aggregate_faithfulness_judgements(completed).model_dump()
    aggregated["repeat_count"] = repeats
    aggregated["aggregation"] = "majority_vote_fail_closed_ties"
    rows.append({"aggregate": aggregated})
    return rows, None


def _queue_recorder(queue: Any) -> UsageRecorder:
    recorder = UsageRecorder()
    original = recorder.record

    def record(payload: dict[str, Any]) -> None:
        original(payload)
        queue.put({"type": "usage", "event": recorder.snapshot()[-1]})

    recorder.record = record  # type: ignore[method-assign]
    return recorder


def _stop_process(process: BaseProcess) -> None:
    if not process.is_alive():
        return
    process.terminate()
    process.join(PROCESS_STOP_GRACE_SECONDS)
    if process.is_alive():
        process.kill()
        process.join(PROCESS_STOP_GRACE_SECONDS)


def _get_nowait(queue: Any) -> dict[str, Any] | None:
    try:
        payload = queue.get(timeout=QUEUE_POLL_SECONDS)
    except Empty:
        return None
    return payload if isinstance(payload, dict) else None


def _drain_queue(queue: Any, recorder: UsageRecorder | None) -> None:
    while True:
        try:
            payload = queue.get(timeout=QUEUE_POLL_SECONDS)
        except Empty:
            return
        if (
            recorder is not None
            and isinstance(payload, dict)
            and payload.get("type") == "usage"
            and isinstance(payload.get("event"), dict)
        ):
            recorder.extend_from_snapshot([payload["event"]])
