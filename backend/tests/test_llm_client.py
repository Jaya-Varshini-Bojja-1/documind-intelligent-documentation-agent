from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from app.agent.schemas import QueryAnalysis
from app.llm.client import LLMClient
from app.llm.errors import (
    LLMConfigError,
    LLMProviderError,
    LLMResponseError,
    LLMTimeoutError,
)
from openai import (
    APIConnectionError,
    APITimeoutError,
    BadRequestError,
    InternalServerError,
)

API_KEY = "sk-test-secret-key"
MODEL = "test-fast-model"


class FakeResponsesAPI:
    def __init__(self, handler: Callable[[dict[str, Any]], Any]) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    def parse(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self._handler(kwargs)


class FakeOpenAI:
    def __init__(self, handler: Callable[[dict[str, Any]], Any]) -> None:
        self.responses = FakeResponsesAPI(handler)


def _analysis() -> QueryAnalysis:
    return QueryAnalysis(
        intent="documentation_question",
        rewritten_query="refresh tokens expire",
        needs_clarification=False,
        clarification_question=None,
        reason="searchable",
    )


def _success_handler(_kwargs: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(output_parsed=_analysis())


def _client(
    handler: Callable[[dict[str, Any]], Any] | None = None,
    **overrides: Any,
) -> tuple[LLMClient, FakeOpenAI]:
    fake = FakeOpenAI(handler if handler is not None else _success_handler)
    params = {
        "api_key": API_KEY,
        "timeout_seconds": 5.0,
        "max_retries": 2,
        "client": fake,
        "sleeper": lambda _delay: None,
    }
    params.update(overrides)
    return LLMClient(**params), fake


def _status_error(cls: type[Exception], status_code: int) -> Exception:
    request = httpx.Request("POST", "https://api.openai.com/v1/responses")
    response = httpx.Response(status_code, request=request)
    return cls("provider failure", response=response, body=None)


def test_parse_returns_structured_output_and_passes_timeout() -> None:
    client, fake = _client()
    result = client.parse(
        model=MODEL,
        schema=QueryAnalysis,
        instructions="analyze",
        input_text="Question",
    )
    assert result.rewritten_query == "refresh tokens expire"
    assert fake.responses.calls[0]["timeout"] == 5.0
    assert fake.responses.calls[0]["model"] == MODEL
    assert fake.responses.calls[0]["text_format"] is QueryAnalysis


def test_parse_requires_api_key_and_model() -> None:
    client, fake = _client(api_key="")
    with pytest.raises(LLMConfigError, match="OPENAI_API_KEY"):
        client.parse(
            model=MODEL,
            schema=QueryAnalysis,
            instructions="analyze",
            input_text="Question",
        )
    assert fake.responses.calls == []

    client, fake = _client()
    with pytest.raises(LLMConfigError, match="model"):
        client.parse(
            model="  ",
            schema=QueryAnalysis,
            instructions="analyze",
            input_text="Question",
        )
    assert fake.responses.calls == []


def test_retryable_timeout_uses_additional_retries() -> None:
    attempts = {"count": 0}

    def handler(_kwargs: dict[str, Any]) -> SimpleNamespace:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise APITimeoutError(
                request=httpx.Request("POST", "https://api.openai.com/v1/responses")
            )
        return SimpleNamespace(output_parsed=_analysis())

    client, fake = _client(handler, max_retries=2)
    result = client.parse(
        model=MODEL,
        schema=QueryAnalysis,
        instructions="analyze",
        input_text="Question",
    )
    assert result.intent == "documentation_question"
    assert len(fake.responses.calls) == 3
    assert all(call["timeout"] == 5.0 for call in fake.responses.calls)


def test_zero_retries_allows_only_one_attempt() -> None:
    def handler(_kwargs: dict[str, Any]) -> SimpleNamespace:
        raise APITimeoutError(
            request=httpx.Request("POST", "https://api.openai.com/v1/responses")
        )

    client, fake = _client(handler, max_retries=0)
    with pytest.raises(LLMTimeoutError):
        client.parse(
            model=MODEL,
            schema=QueryAnalysis,
            instructions="analyze",
            input_text="Question",
        )
    assert len(fake.responses.calls) == 1


def test_non_retryable_4xx_is_not_retried() -> None:
    def handler(_kwargs: dict[str, Any]) -> SimpleNamespace:
        raise _status_error(BadRequestError, 400)

    client, fake = _client(handler, max_retries=2)
    with pytest.raises(LLMProviderError):
        client.parse(
            model=MODEL,
            schema=QueryAnalysis,
            instructions="analyze",
            input_text="Question",
        )
    assert len(fake.responses.calls) == 1


def test_connection_error_is_wrapped_as_provider_error() -> None:
    def handler(_kwargs: dict[str, Any]) -> SimpleNamespace:
        raise APIConnectionError(
            request=httpx.Request("POST", "https://api.openai.com/v1/responses")
        )

    client, fake = _client(handler, max_retries=0)
    with pytest.raises(LLMProviderError, match="LLM provider request failed"):
        client.parse(
            model=MODEL,
            schema=QueryAnalysis,
            instructions="analyze",
            input_text="Question",
        )
    assert len(fake.responses.calls) == 1


def test_retryable_5xx_is_retried_until_exhausted() -> None:
    def handler(_kwargs: dict[str, Any]) -> SimpleNamespace:
        raise _status_error(InternalServerError, 500)

    client, fake = _client(handler, max_retries=2)
    with pytest.raises(LLMProviderError):
        client.parse(
            model=MODEL,
            schema=QueryAnalysis,
            instructions="analyze",
            input_text="Question",
        )
    assert len(fake.responses.calls) == 3


def test_malformed_structured_output_retries_once_when_attempts_remain() -> None:
    attempts = {"count": 0}

    def handler(_kwargs: dict[str, Any]) -> SimpleNamespace:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return SimpleNamespace(output_parsed=None)
        return SimpleNamespace(output_parsed=_analysis())

    client, fake = _client(handler, max_retries=2)
    result = client.parse(
        model=MODEL,
        schema=QueryAnalysis,
        instructions="analyze",
        input_text="Question",
    )
    assert result.needs_clarification is False
    assert len(fake.responses.calls) == 2


def test_malformed_structured_output_is_not_retried_when_max_retries_is_zero() -> None:
    def handler(_kwargs: dict[str, Any]) -> SimpleNamespace:
        return SimpleNamespace(output_parsed={"intent": "nope"})

    client, fake = _client(handler, max_retries=0)
    with pytest.raises(LLMResponseError):
        client.parse(
            model=MODEL,
            schema=QueryAnalysis,
            instructions="analyze",
            input_text="Question",
        )
    assert len(fake.responses.calls) == 1


def test_second_malformed_structured_output_fails_closed() -> None:
    def handler(_kwargs: dict[str, Any]) -> SimpleNamespace:
        return SimpleNamespace(output_parsed=None)

    client, fake = _client(handler, max_retries=2)
    with pytest.raises(LLMResponseError):
        client.parse(
            model=MODEL,
            schema=QueryAnalysis,
            instructions="analyze",
            input_text="Question",
        )
    assert len(fake.responses.calls) == 2


def test_generated_answer_schema_rejects_free_form_answer() -> None:
    from app.agent.schemas import GeneratedAnswer
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        GeneratedAnswer.model_validate(
            {
                "response_kind": "answered",
                "answer": "Tokens expire after 3600 seconds.",
                "claims": [
                    {
                        "claim_id": "K1",
                        "text": "Tokens expire after 3600 seconds.",
                        "citation_ids": ["C1"],
                    }
                ],
                "limitations": [],
            }
        )


def test_claim_requires_citation_ids() -> None:
    from app.agent.schemas import GeneratedClaim
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        GeneratedClaim(claim_id="K1", text="Tokens expire.", citation_ids=[])


def test_parse_records_usage_only_when_recorder_is_provided() -> None:
    recorded: list[dict[str, Any]] = []

    def handler(_kwargs: dict[str, Any]) -> SimpleNamespace:
        return SimpleNamespace(
            output_parsed=_analysis(),
            usage=SimpleNamespace(input_tokens=11, output_tokens=7, total_tokens=18),
        )

    client, _fake = _client(handler, usage_recorder=recorded.append)
    result = client.parse(
        model=MODEL,
        schema=QueryAnalysis,
        instructions="analyze",
        input_text="Question",
    )
    assert result.rewritten_query == "refresh tokens expire"
    assert recorded[0]["input_tokens"] == 11
    assert recorded[0]["output_tokens"] == 7

    silent, _fake = _client(handler)
    silent.parse(
        model=MODEL,
        schema=QueryAnalysis,
        instructions="analyze",
        input_text="Question",
    )


def test_from_settings_disables_sdk_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class FakeCtor:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)
            self.responses = FakeResponsesAPI(_success_handler)

    monkeypatch.setattr("app.llm.client.OpenAI", FakeCtor)
    client = LLMClient(api_key=API_KEY, timeout_seconds=7.0, max_retries=1)
    client.parse(
        model=MODEL,
        schema=QueryAnalysis,
        instructions="analyze",
        input_text="Question",
    )
    assert captured["max_retries"] == 0
    assert captured["timeout"] == 7.0
    assert captured["api_key"] == API_KEY
