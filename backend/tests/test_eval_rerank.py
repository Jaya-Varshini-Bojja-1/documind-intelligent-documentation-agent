from __future__ import annotations

import pytest
from app.evaluation.rerank import rerank_candidates
from app.evaluation.schemas import RerankResult
from app.llm.errors import LLMProviderError, LLMTimeoutError

from tests.helpers_ask import make_chunk, make_settings


class Scripted:
    def __init__(self, responses):
        self.responses = list(responses)

    def parse(self, **kwargs):
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        schema = kwargs["schema"]
        if isinstance(item, schema):
            return item
        return schema.model_validate(item)


def test_valid_rerank_reorders_candidates(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    from uuid import UUID

    first = make_chunk()
    second = make_chunk(chunk_id=UUID("00000000-0000-0000-0000-00000000000b"))
    llm = Scripted([RerankResult(ordered_citation_ids=["C2", "C1"])])
    result = rerank_candidates("tokens", [first, second], settings=settings, llm=llm)
    assert result["rerank_failed"] is False
    assert result["selected_chunk_ids"][0] == str(second.chunk_id)


def test_duplicate_ids_fall_back_to_hybrid_order(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    first = make_chunk()
    from uuid import UUID

    second = make_chunk(chunk_id=UUID("00000000-0000-0000-0000-00000000000b"))
    llm = Scripted([RerankResult(ordered_citation_ids=["C1", "C1"])])
    result = rerank_candidates("tokens", [first, second], settings=settings, llm=llm)
    assert result["rerank_failed"] is True
    assert result["rerank_status"] == "malformed"
    assert result["selected_chunk_ids"] == [str(first.chunk_id), str(second.chunk_id)]


def test_timeout_falls_back_to_hybrid_order(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    first = make_chunk()
    llm = Scripted([LLMTimeoutError("timeout")])
    result = rerank_candidates("tokens", [first], settings=settings, llm=llm)
    assert result["rerank_failed"] is True
    assert result["rerank_status"] == "timeout"
    assert result["chunks"] == [first]


def test_provider_error_falls_back_to_hybrid_order(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    first = make_chunk()
    llm = Scripted([LLMProviderError("LLM provider request failed")])
    result = rerank_candidates("tokens", [first], settings=settings, llm=llm)
    assert result["rerank_failed"] is True
    assert result["rerank_status"] == "provider_error"
    assert result["chunks"] == [first]


def test_rerank_does_not_swallow_programming_errors(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    first = make_chunk()
    llm = Scripted([TypeError("bad rerank contract")])
    with pytest.raises(TypeError, match="bad rerank contract"):
        rerank_candidates("tokens", [first], settings=settings, llm=llm)
