from __future__ import annotations

import json
import multiprocessing
import time
from functools import partial
from uuid import UUID

import pytest
from app.evaluation.cli import main
from app.evaluation.errors import EvaluationError
from app.evaluation.judge import (
    aggregate_correctness_judgements,
    aggregate_faithfulness_judgements,
    safe_correctness,
    safe_faithfulness,
)
from app.evaluation.prompts import (
    CORRECTNESS_JUDGE_INSTRUCTIONS,
    FAITHFULNESS_JUDGE_INSTRUCTIONS,
)
from app.evaluation.report import export_report
from app.evaluation.runner import (
    _repeat_correctness,
    _repeat_faithfulness,
    run_evaluation,
)
from app.evaluation.schemas import (
    CorrectnessJudgement,
    EvalQuestion,
    FaithfulnessJudgement,
    GoldLocator,
)
from app.evaluation.timeout import (
    QuestionTimeoutError,
    _await_result,
    emit_usage_then_sleep,
    put_result_and_exit,
    run_callable_with_timeout,
    sleep_then_return,
)
from app.evaluation.usage import UsageRecorder, observe_embeddings, observe_llm
from app.llm.prompts import VERIFY_INSTRUCTIONS

from tests.helpers_ask import ScriptedLLM, make_settings
from tests.helpers_eval import fake_embeddings


def test_correctness_and_faithfulness_prompts_are_distinct() -> None:
    assert CORRECTNESS_JUDGE_INSTRUCTIONS != FAITHFULNESS_JUDGE_INSTRUCTIONS
    assert CORRECTNESS_JUDGE_INSTRUCTIONS != VERIFY_INSTRUCTIONS
    assert FAITHFULNESS_JUDGE_INSTRUCTIONS != VERIFY_INSTRUCTIONS
    assert "complete" in CORRECTNESS_JUDGE_INSTRUCTIONS
    assert "partial" in CORRECTNESS_JUDGE_INSTRUCTIONS


def test_validate_dataset_cli() -> None:
    assert main(["validate-dataset"]) == 0


def test_tune_check_cli_rejects_test_source() -> None:
    assert main(["tune-check", "--metrics-source", "test"]) == 2
    assert main(["tune-check", "--split", "dev"]) == 0


def test_judge_repeats_must_be_positive() -> None:
    with pytest.raises(EvaluationError):
        run_evaluation(judge_repeats=0, ingest=False)
    assert main(["run", "--judge-repeats", "0"]) == 2


def test_repeated_judgements_use_fail_closed_majority() -> None:
    aggregated = aggregate_correctness_judgements(
        [
            CorrectnessJudgement(
                correct=True,
                complete=True,
                rationale="one",
            ),
            CorrectnessJudgement(
                correct=False,
                complete=False,
                missing_expected_facts=["ttl"],
                rationale="two",
            ),
        ]
    )
    assert aggregated.correct is False
    faithful = aggregate_faithfulness_judgements(
        [
            FaithfulnessJudgement(
                faithful=True,
                claims=[{"claim_id": "K1", "supported": True}],
                rationale="one",
            ),
            FaithfulnessJudgement(
                faithful=True,
                claims=[{"claim_id": "K1", "supported": True}],
                rationale="two",
            ),
            FaithfulnessJudgement(
                faithful=False,
                claims=[{"claim_id": "K1", "supported": False}],
                rationale="three",
            ),
        ]
    )
    assert faithful.faithful is True
    assert faithful.claims[0].supported is True


def test_process_timeout_stops_before_sleep_completes() -> None:
    started = time.perf_counter()
    with pytest.raises(QuestionTimeoutError):
        run_callable_with_timeout(
            partial(sleep_then_return, 8),
            timeout_seconds=1.5,
        )
    elapsed = time.perf_counter() - started
    assert elapsed < 4.5
    assert sleep_then_return(0) == "completed"


def _answer_question() -> EvalQuestion:
    return EvalQuestion(
        id="dev-001",
        split="dev",
        category="factual",
        question="How long do access tokens last?",
        expected_behavior="answer",
        expected_answer="Access tokens expire after 900 seconds.",
        must_include=["900"],
        expected_evidence=[
            GoldLocator(
                filename="nimbus-authentication.md",
                excerpt="Access tokens expire after 900 seconds.",
            )
        ],
    )


def test_slow_judge_times_out_within_question_deadline() -> None:
    started = time.perf_counter()
    with pytest.raises(QuestionTimeoutError):
        run_callable_with_timeout(
            partial(sleep_then_return, 8),
            timeout_seconds=1.5,
        )
    elapsed = time.perf_counter() - started
    assert elapsed < 4.5


def test_process_queue_reads_result_after_worker_exits() -> None:
    context = multiprocessing.get_context("spawn")
    queue: multiprocessing.Queue[object] = context.Queue()
    process = context.Process(target=put_result_and_exit, args=(queue,))
    process.start()
    process.join(5)
    assert process.is_alive() is False
    payload = _await_result(
        process,
        queue,
        time.perf_counter() + 1.0,
        recorder=None,
    )
    assert payload["result"] == "completed"


def test_partial_usage_is_retained_when_worker_times_out() -> None:
    context = multiprocessing.get_context("spawn")
    queue: multiprocessing.Queue[object] = context.Queue()
    process = context.Process(target=emit_usage_then_sleep, args=(queue, 8))
    recorder = UsageRecorder()
    process.start()
    started = time.perf_counter()
    with pytest.raises(QuestionTimeoutError):
        _await_result(
            process,
            queue,
            time.perf_counter() + 1.5,
            recorder=recorder,
        )
    elapsed = time.perf_counter() - started
    assert elapsed < 4.5
    assert process.is_alive() is False
    assert recorder.events
    assert recorder.events[0].input_tokens == 3
    assert recorder.events[0].model == "answer-model"


def test_injected_clients_record_usage_events(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    recorder = UsageRecorder()
    llm = observe_llm(
        ScriptedLLM(
            [
                CorrectnessJudgement(
                    correct=True,
                    complete=True,
                    rationale="ok",
                )
            ]
        ),
        recorder,
    )
    embeddings = observe_embeddings(fake_embeddings(), recorder)
    judgement = llm.parse(
        model=settings.llm_judge_model,
        schema=CorrectnessJudgement,
        instructions="judge",
        input_text="answer",
    )
    vectors = embeddings.embed_texts(["tokens"])
    assert judgement.correct is True
    assert vectors
    purposes = {event.purpose for event in recorder.events}
    assert "correctness" in purposes
    assert "embedding" in purposes


def test_duplicate_variants_are_rejected_before_run_creation(monkeypatch) -> None:
    def boom(**_kwargs):
        raise AssertionError("evaluation run must not start")

    monkeypatch.setattr("app.evaluation.runner.ingest_corpus", boom)
    monkeypatch.setattr("app.evaluation.runner.create_run", boom)
    with pytest.raises(EvaluationError, match="Duplicate variants"):
        run_evaluation(variants=["A", "A"], ingest=True)
    assert main(["run", "--variants", "A,A"]) == 2


class _ExplodingLLM:
    def parse(self, **_kwargs):
        raise RuntimeError("provider body postgresql://secret")


def test_unexpected_judge_exceptions_are_isolated(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    question = _answer_question()
    judgement, error = safe_correctness(
        question,
        answer="Access tokens expire after 900 seconds.",
        status="answered",
        settings=settings,
        llm=_ExplodingLLM(),
    )
    assert judgement is None
    assert error == "judge_error"
    faithful, faith_error = safe_faithfulness(
        question_text=question.question,
        claims=[{"claim_id": "K1", "text": "900 seconds", "citation_ids": ["C1"]}],
        citations=[],
        settings=settings,
        llm=_ExplodingLLM(),
    )
    assert faithful is None
    assert faith_error == "judge_error"

    rows, correctness_error, timed_out = _repeat_correctness(
        question,
        answer="Access tokens expire after 900 seconds.",
        status="answered",
        settings=settings,
        llm=_ExplodingLLM(),
        repeats=1,
        deadline=time.perf_counter() + 5,
    )
    assert timed_out is False
    assert correctness_error == "correctness_judge_error"
    assert rows[0]["error"] == "correctness_judge_error"
    assert all("aggregate" not in row for row in rows)

    faith_rows, faithfulness_error, faith_timed_out = _repeat_faithfulness(
        question_text=question.question,
        claims=[{"claim_id": "K1", "text": "900 seconds", "citation_ids": ["C1"]}],
        citations=[],
        settings=settings,
        llm=_ExplodingLLM(),
        repeats=1,
        deadline=time.perf_counter() + 5,
    )
    assert faith_timed_out is False
    assert faithfulness_error == "faithfulness_judge_error"
    assert faith_rows[0]["error"] == "faithfulness_judge_error"


def test_cli_hides_unexpected_exception_details(monkeypatch, capsys) -> None:
    def boom(*_args, **_kwargs):
        raise RuntimeError("postgresql://documind:secret@localhost/documind")

    monkeypatch.setattr("app.evaluation.cli.validate_dataset", boom)
    assert main(["validate-dataset"]) == 1
    captured = capsys.readouterr()
    assert "postgresql://" not in captured.err
    assert "secret" not in captured.err
    assert "unexpected_error" in captured.err


def test_jsonl_export_includes_metric_records(monkeypatch, tmp_path) -> None:
    settings = make_settings(monkeypatch, eval_runs_dir=tmp_path)
    run_id = UUID("00000000-0000-0000-0000-0000000000e1")
    run = {
        "id": run_id,
        "split": "dev",
        "held_out": False,
        "status": "completed",
        "snapshot": {"split": "dev"},
        "summary": {"run_id": str(run_id)},
    }
    items = [{"run_id": run_id, "question_id": "dev-001", "variant": "A"}]
    metrics = [
        {
            "run_id": run_id,
            "question_id": "dev-001",
            "variant": "A",
            "scope": "item",
            "metrics": {"correctness": 1.0},
        },
        {
            "run_id": run_id,
            "question_id": None,
            "variant": "A",
            "scope": "aggregate",
            "metrics": {"item_count": 1},
        },
    ]
    monkeypatch.setattr("app.evaluation.report.get_run", lambda *_a, **_k: run)
    monkeypatch.setattr("app.evaluation.report.list_run_items", lambda *_a, **_k: items)
    monkeypatch.setattr(
        "app.evaluation.report.list_run_metrics", lambda *_a, **_k: metrics
    )
    path = export_report(run_id, fmt="jsonl", settings=settings)
    records = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
    ]
    metric_records = [row for row in records if row["type"] == "metric"]
    assert [row["type"] for row in records] == ["run", "item", "metric", "metric"]
    assert len(metric_records) == len(metrics)
    assert {row["scope"] for row in metric_records} == {"item", "aggregate"}
    assert all(row["run_id"] == str(run_id) for row in metric_records)
