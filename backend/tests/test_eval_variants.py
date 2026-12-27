from __future__ import annotations

from app.evaluation.schemas import ExecutionQuestion, RerankResult
from app.evaluation.variants import run_variant
from app.llm.errors import LLMTimeoutError

from tests.helpers_ask import (
    ScriptedLLM,
    draft_answered,
    make_chunk,
    make_settings,
)


def test_variant_a_uses_naive_retrieval(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    called = {"naive": 0, "hybrid": 0}

    def fake_naive(*args, **kwargs):
        called["naive"] += 1
        return [make_chunk()]

    def fake_hybrid(*args, **kwargs):
        called["hybrid"] += 1
        return [make_chunk()]

    monkeypatch.setattr("app.evaluation.variants.retrieve_naive", fake_naive)
    monkeypatch.setattr("app.evaluation.variants.retrieve_hybrid", fake_hybrid)
    llm = ScriptedLLM([draft_answered()])
    item = run_variant(
        "A",
        ExecutionQuestion(id="dev-001", question="How long do tokens last?"),
        collection_id=make_chunk().collection_id,
        settings=settings,
        llm=llm,
        embeddings=None,  # type: ignore[arg-type]
    )
    assert called == {"naive": 1, "hybrid": 0}
    assert item["status"] == "ok"


def test_variant_d_calls_ask_collection(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    called = {"ask": 0}

    class Result:
        request_id = make_chunk().chunk_id
        collection_id = make_chunk().collection_id
        status = "answered"
        answer = "ok"
        clarification_question = None
        abstention_reason = None
        claims = []
        citations = []
        trace = None

    def fake_ask(*args, **kwargs):
        called["ask"] += 1
        return Result()

    monkeypatch.setattr("app.evaluation.variants.ask_collection", fake_ask)
    item = run_variant(
        "D",
        ExecutionQuestion(id="dev-001", question="How long do tokens last?"),
        collection_id=make_chunk().collection_id,
        settings=settings,
        llm=ScriptedLLM([]),
        embeddings=None,  # type: ignore[arg-type]
    )
    assert called["ask"] == 1
    assert item["result"]["status"] == "answered"


def test_variant_c_records_rerank_and_generates(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    monkeypatch.setattr(
        "app.evaluation.variants.retrieve_hybrid_candidates",
        lambda *args, **kwargs: [make_chunk()],
    )
    llm = ScriptedLLM([RerankResult(ordered_citation_ids=["C1"]), draft_answered()])
    item = run_variant(
        "C",
        ExecutionQuestion(id="dev-001", question="How long do tokens last?"),
        collection_id=make_chunk().collection_id,
        settings=settings,
        llm=llm,
        embeddings=None,  # type: ignore[arg-type]
    )
    assert item["rerank_status"] == "ok"
    assert item["status"] == "ok"


def test_variant_c_falls_back_when_rerank_times_out(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    monkeypatch.setattr(
        "app.evaluation.variants.retrieve_hybrid_candidates",
        lambda *args, **kwargs: [make_chunk()],
    )
    llm = ScriptedLLM([LLMTimeoutError("timeout"), draft_answered()])
    item = run_variant(
        "C",
        ExecutionQuestion(id="dev-001", question="How long do tokens last?"),
        collection_id=make_chunk().collection_id,
        settings=settings,
        llm=llm,
        embeddings=None,  # type: ignore[arg-type]
    )
    assert item["rerank_failed"] is True
    assert item["rerank_status"] == "timeout"
    assert item["status"] == "ok"


def test_variant_execution_isolates_unexpected_errors(monkeypatch) -> None:
    settings = make_settings(monkeypatch)

    def boom(*args, **kwargs):
        raise RuntimeError("secret-token-should-not-leak")

    monkeypatch.setattr("app.evaluation.variants.retrieve_naive", boom)
    item = run_variant(
        "A",
        ExecutionQuestion(id="dev-001", question="How long do tokens last?"),
        collection_id=make_chunk().collection_id,
        settings=settings,
        llm=ScriptedLLM([]),
        embeddings=None,  # type: ignore[arg-type]
    )
    assert item["status"] == "invalid_output"
    assert item["error_code"] == "execution_error"
    assert "secret-token-should-not-leak" not in str(item)
