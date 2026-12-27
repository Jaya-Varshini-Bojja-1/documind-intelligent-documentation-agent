from __future__ import annotations

import time

import pytest
from app.db import open_pool
from app.evaluation.corpus import ingest_corpus, list_collection_chunks
from app.evaluation.dataset import load_questions
from app.evaluation.locators import require_unique_resolution, resolve_locator
from app.evaluation.runner import run_evaluation
from app.evaluation.schemas import EvalQuestion, ExecutionQuestion, GoldLocator
from app.evaluation.store import get_run, list_run_items, list_run_metrics
from app.repositories import get_default_collection, list_documents

from tests.helpers_ask import (
    ScriptedLLM,
    analysis_ok,
    draft_answered,
    grade_sufficient,
    make_settings,
    verify_pass,
)
from tests.helpers_eval import fake_embeddings

pytestmark = pytest.mark.integration


class EvalLLM(ScriptedLLM):
    def parse(self, **kwargs):
        schema = kwargs["schema"]
        name = schema.__name__
        if name == "RerankResult":
            return schema.model_validate({"ordered_citation_ids": ["C1"]})
        if name == "CorrectnessJudgement":
            return schema.model_validate(
                {
                    "correct": True,
                    "complete": True,
                    "missing_expected_facts": [],
                    "contradictions": [],
                    "rationale": "Matches expected facts.",
                }
            )
        if name == "FaithfulnessJudgement":
            return schema.model_validate(
                {
                    "faithful": True,
                    "claims": [{"claim_id": "K1", "supported": True}],
                    "rationale": "Supported by cited excerpts.",
                }
            )
        if name == "QueryAnalysis":
            return analysis_ok()
        if name == "EvidenceGrade":
            return grade_sufficient()
        if name == "GeneratedAnswer":
            return draft_answered()
        if name == "VerificationResult":
            self.calls.append(kwargs)
            return verify_pass()
        return super().parse(**kwargs)


def test_gold_locators_resolve_uniquely(postgres_ready, db_conn) -> None:
    open_pool()
    summary = ingest_corpus(embeddings=fake_embeddings(), connection=db_conn)
    from uuid import UUID

    collection_id = UUID(str(summary["collection_id"]))
    chunks = list_collection_chunks(collection_id, connection=db_conn)
    questions = load_questions(split="dev") + load_questions(
        split="test", confirm_held_out=True
    )
    for question in questions:
        for locator in question.expected_evidence:
            require_unique_resolution(resolve_locator(locator, chunks))


def test_variants_run_and_persist_snapshot(
    postgres_ready, db_conn, monkeypatch
) -> None:
    open_pool()
    settings = make_settings(monkeypatch)
    ingest_corpus(
        settings=settings,
        embeddings=fake_embeddings(),
        connection=db_conn,
    )
    default = get_default_collection(connection=db_conn)
    before = list_documents(default.id, connection=db_conn)
    llm = EvalLLM([])
    summary = run_evaluation(
        split="dev",
        variants=["A", "E"],
        settings=settings,
        llm=llm,
        embeddings=fake_embeddings(),
        connection=db_conn,
        ingest=False,
    )
    assert summary["label"] == "DEVELOPMENT"
    assert summary["held_out"] is False
    run = get_run(summary["run_id"], connection=db_conn)
    snapshot = run["snapshot"]
    assert snapshot["schema_versions"][-1] == "004"
    assert "sk-test" not in str(snapshot)
    after = list_documents(default.id, connection=db_conn)
    assert [item.id for item in before] == [item.id for item in after]
    verify_calls = [
        call for call in llm.calls if call["schema"].__name__ == "VerificationResult"
    ]
    # Variant A does not verify; variant E must not verify either.
    assert verify_calls == []


def test_judge_repeats_persist_individual_rows(
    postgres_ready, db_conn, monkeypatch
) -> None:
    open_pool()
    settings = make_settings(monkeypatch)
    ingest_corpus(
        settings=settings,
        embeddings=fake_embeddings(),
        connection=db_conn,
    )
    llm = EvalLLM([])
    question = EvalQuestion(
        id="dev-repeat",
        split="dev",
        category="factual",
        question="How long do refresh tokens last?",
        expected_behavior="answer",
        expected_answer="Refresh tokens expire after 3600 seconds.",
        must_include=["3600"],
        expected_evidence=[
            GoldLocator(
                filename="nimbus-authentication.md",
                excerpt="Refresh tokens expire after 3600 seconds.",
            )
        ],
    )
    monkeypatch.setattr(
        "app.evaluation.runner.load_execution_questions",
        lambda **kwargs: [
            ExecutionQuestion(id=question.id, question=question.question)
        ],
    )
    monkeypatch.setattr(
        "app.evaluation.runner.load_questions",
        lambda **kwargs: [question],
    )
    summary = run_evaluation(
        split="dev",
        variants=["A"],
        judge_repeats=2,
        settings=settings,
        llm=llm,
        embeddings=fake_embeddings(),
        connection=db_conn,
        ingest=False,
    )
    rows = db_conn.execute(
        """
        SELECT kind, payload
        FROM eval_run_judgements
        WHERE run_id = %s
        ORDER BY question_id, kind, payload->>'repeat_index'
        """,
        (summary["run_id"],),
    ).fetchall()
    correctness = [row for row in rows if row[0] == "correctness"]
    assert correctness
    indexes = {row[1]["repeat_index"] for row in correctness}
    assert indexes == {0, 1}


def test_question_timeout_records_status_and_continues(
    postgres_ready, db_conn, monkeypatch
) -> None:
    open_pool()
    settings = make_settings(monkeypatch, eval_question_timeout_seconds=0.3)
    ingest_corpus(
        settings=settings,
        embeddings=fake_embeddings(),
        connection=db_conn,
    )
    calls = {"count": 0}

    def slow_first(*args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            time.sleep(3)
        return {
            "question_id": args[1].id,
            "variant": args[0],
            "status": "ok",
            "error_code": None,
            "latency_ms": 1,
            "result": {
                "status": "answered",
                "answer": "Access tokens expire after 900 seconds.",
                "claims": [
                    {
                        "claim_id": "K1",
                        "text": "Access tokens expire after 900 seconds.",
                        "citation_ids": ["C1"],
                    }
                ],
                "citations": [],
                "retrieved": [],
            },
        }

    monkeypatch.setattr("app.evaluation.runner.run_variant", slow_first)
    started = time.perf_counter()
    summary = run_evaluation(
        split="dev",
        variants=["A"],
        settings=settings,
        llm=EvalLLM([]),
        embeddings=fake_embeddings(),
        connection=db_conn,
        ingest=False,
    )
    elapsed = time.perf_counter() - started
    items = list_run_items(summary["run_id"], connection=db_conn)
    statuses = [item["status"] for item in items]
    assert "timeout" in statuses
    assert statuses.count("timeout") == 1
    assert len(items) == 20
    assert elapsed < 20
    run = get_run(summary["run_id"], connection=db_conn)
    assert run["status"] == "completed"


def _repeat_question(question_id: str) -> EvalQuestion:
    return EvalQuestion(
        id=question_id,
        split="dev",
        category="factual",
        question="How long do refresh tokens last?",
        expected_behavior="answer",
        expected_answer="Refresh tokens expire after 3600 seconds.",
        must_include=["3600"],
        expected_evidence=[
            GoldLocator(
                filename="nimbus-authentication.md",
                excerpt="Refresh tokens expire after 3600 seconds.",
            )
        ],
    )


class FaithfulnessExplodesOnce(EvalLLM):
    def __init__(self) -> None:
        super().__init__([])
        self.faith_calls = 0

    def parse(self, **kwargs):
        if kwargs["schema"].__name__ == "FaithfulnessJudgement":
            self.faith_calls += 1
            if self.faith_calls == 1:
                raise RuntimeError("provider body postgresql://secret")
        return super().parse(**kwargs)


class CorrectnessExplodesOnce(EvalLLM):
    def __init__(self) -> None:
        super().__init__([])
        self.correct_calls = 0

    def parse(self, **kwargs):
        if kwargs["schema"].__name__ == "CorrectnessJudgement":
            self.correct_calls += 1
            if self.correct_calls == 1:
                raise RuntimeError("provider body postgresql://secret")
        return super().parse(**kwargs)


def _run_two_questions(monkeypatch, db_conn, llm):
    settings = make_settings(monkeypatch)
    ingest_corpus(
        settings=settings,
        embeddings=fake_embeddings(),
        connection=db_conn,
    )
    questions = [_repeat_question("dev-one"), _repeat_question("dev-two")]
    monkeypatch.setattr(
        "app.evaluation.runner.load_execution_questions",
        lambda **kwargs: [
            ExecutionQuestion(id=item.id, question=item.question) for item in questions
        ],
    )
    monkeypatch.setattr(
        "app.evaluation.runner.load_questions",
        lambda **kwargs: questions,
    )
    return run_evaluation(
        split="dev",
        variants=["A"],
        settings=settings,
        llm=llm,
        embeddings=fake_embeddings(),
        connection=db_conn,
        ingest=False,
    )


def test_faithfulness_exception_preserves_correctness_and_later_questions(
    postgres_ready, db_conn, monkeypatch
) -> None:
    open_pool()
    summary = _run_two_questions(monkeypatch, db_conn, FaithfulnessExplodesOnce())
    items = {
        item["question_id"]: item
        for item in list_run_items(summary["run_id"], connection=db_conn)
    }
    metrics = {
        row["question_id"]: row["metrics"]
        for row in list_run_metrics(summary["run_id"], connection=db_conn)
        if row["scope"] == "item"
    }
    assert items["dev-one"]["status"] == "judge_error"
    assert items["dev-two"]["status"] == "ok"
    assert metrics["dev-one"]["correctness"] == 1.0
    assert metrics["dev-one"]["faithfulness"] is None
    assert metrics["dev-one"]["faithfulness_judge_error"] == "faithfulness_judge_error"
    assert metrics["dev-two"]["correctness"] == 1.0
    assert metrics["dev-two"]["faithfulness"] == 1.0
    assert summary["variants"]["A"]["correctness_completed"] == 1.0


def test_correctness_exception_preserves_faithfulness_and_later_questions(
    postgres_ready, db_conn, monkeypatch
) -> None:
    open_pool()
    summary = _run_two_questions(monkeypatch, db_conn, CorrectnessExplodesOnce())
    items = {
        item["question_id"]: item
        for item in list_run_items(summary["run_id"], connection=db_conn)
    }
    metrics = {
        row["question_id"]: row["metrics"]
        for row in list_run_metrics(summary["run_id"], connection=db_conn)
        if row["scope"] == "item"
    }
    assert items["dev-one"]["status"] == "judge_error"
    assert items["dev-two"]["status"] == "ok"
    assert metrics["dev-one"]["correctness"] is None
    assert metrics["dev-one"]["correctness_judge_error"] == "correctness_judge_error"
    assert metrics["dev-one"]["faithfulness"] == 1.0
    assert metrics["dev-two"]["faithfulness"] == 1.0
    assert summary["variants"]["A"]["faithfulness"]["mean"] == 1.0
