from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from app.agent.schemas import QueryAnalysis
from app.llm import client as llm_client
from app.llm.client import LLMClient
from app.llm.errors import (
    LLMConfigError,
    LLMProviderError,
    LLMResponseError,
    LLMTimeoutError,
)
from google.genai import errors as genai_errors

API_KEY = "test-secret-key"
MODEL = "test-fast-model"
VALID_JSON = (
    '{"intent": "documentation_question", '
    '"rewritten_query": "refresh tokens expire", '
    '"needs_clarification": false}'
)


class FakeModelsAPI:
    def __init__(self, handler: Callable[[dict[str, Any]], Any]) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self._handler(kwargs)


class FakeGemini:
    def __init__(self, handler: Callable[[dict[str, Any]], Any]) -> None:
        self.models = FakeModelsAPI(handler)


def _response(text: str = VALID_JSON) -> SimpleNamespace:
    usage = SimpleNamespace(
        prompt_token_count=11, candidates_token_count=7, total_token_count=18
    )
    return SimpleNamespace(text=text, usage_metadata=usage)


def _client(
    handler: Callable[[dict[str, Any]], Any] | None = None,
    **overrides: Any,
) -> tuple[LLMClient, FakeGemini]:
    fake = FakeGemini(handler if handler is not None else (lambda _k: _response()))
    params = {
        "api_key": API_KEY,
        "timeout_seconds": 5.0,
        "max_retries": 2,
        "client": fake,
        "sleeper": lambda _delay: None,
    }
    params.update(overrides)
    return LLMClient(**params), fake


def _parse(client: LLMClient, model: str = MODEL) -> QueryAnalysis:
    return client.parse(
        model=model,
        schema=QueryAnalysis,
        instructions="analyze",
        input_text="Question",
    )


def _api_error(cls: type[Exception], code: int) -> Exception:
    return cls(code, {"error": {"message": "provider failure"}})


def test_parse_returns_structured_output_and_sends_schema() -> None:
    client, fake = _client()
    result = _parse(client)
    assert result.rewritten_query == "refresh tokens expire"
    call = fake.models.calls[0]
    assert call["model"] == MODEL
    assert call["contents"] == "Question"
    config = call["config"]
    assert config.system_instruction == "analyze"
    assert config.response_mime_type == "application/json"
    assert config.response_json_schema == QueryAnalysis.model_json_schema()
    assert config.http_options.timeout == 5000


def test_parse_requires_api_key_and_model() -> None:
    client, fake = _client(api_key="")
    with pytest.raises(LLMConfigError, match="GEMINI_API_KEY"):
        _parse(client)
    assert fake.models.calls == []

    client, fake = _client()
    with pytest.raises(LLMConfigError, match="model"):
        _parse(client, model="  ")
    assert fake.models.calls == []


def test_retryable_timeout_uses_additional_retries() -> None:
    attempts = {"count": 0}

    def handler(_kwargs: dict[str, Any]) -> SimpleNamespace:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise httpx.ReadTimeout("slow")
        return _response()

    client, fake = _client(handler, max_retries=2)
    assert _parse(client).intent == "documentation_question"
    assert len(fake.models.calls) == 3


def test_persistent_timeout_maps_to_timeout_error() -> None:
    def handler(_kwargs: dict[str, Any]) -> SimpleNamespace:
        raise httpx.ReadTimeout("slow")

    client, _fake = _client(handler, max_retries=1)
    with pytest.raises(LLMTimeoutError):
        _parse(client)


def test_zero_retries_allows_only_one_attempt() -> None:
    def handler(_kwargs: dict[str, Any]) -> SimpleNamespace:
        raise _api_error(genai_errors.ServerError, 503)

    client, fake = _client(handler, max_retries=0)
    with pytest.raises(LLMProviderError):
        _parse(client)
    assert len(fake.models.calls) == 1


def test_rate_limit_is_retried() -> None:
    attempts = {"count": 0}

    def handler(_kwargs: dict[str, Any]) -> SimpleNamespace:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise _api_error(genai_errors.ClientError, 429)
        return _response()

    client, fake = _client(handler)
    _parse(client)
    assert len(fake.models.calls) == 2


def test_non_retryable_4xx_is_not_retried() -> None:
    def handler(_kwargs: dict[str, Any]) -> SimpleNamespace:
        raise _api_error(genai_errors.ClientError, 400)

    client, fake = _client(handler)
    with pytest.raises(LLMProviderError):
        _parse(client)
    assert len(fake.models.calls) == 1


def test_connection_error_is_wrapped_as_provider_error() -> None:
    def handler(_kwargs: dict[str, Any]) -> SimpleNamespace:
        raise httpx.ConnectError("refused")

    client, fake = _client(handler, max_retries=0)
    with pytest.raises(LLMProviderError) as excinfo:
        _parse(client)
    assert not isinstance(excinfo.value, LLMTimeoutError)
    assert len(fake.models.calls) == 1


def test_malformed_structured_output_retries_once() -> None:
    texts = iter(["not json", VALID_JSON])
    client, fake = _client(lambda _k: _response(next(texts)))
    assert _parse(client).intent == "documentation_question"
    assert len(fake.models.calls) == 2


def test_malformed_structured_output_is_not_retried_when_max_retries_is_zero() -> None:
    client, fake = _client(lambda _k: _response("not json"), max_retries=0)
    with pytest.raises(LLMResponseError):
        _parse(client)
    assert len(fake.models.calls) == 1


def test_second_malformed_structured_output_fails_closed() -> None:
    client, fake = _client(lambda _k: _response("{}"))
    with pytest.raises(LLMResponseError):
        _parse(client)
    assert len(fake.models.calls) == 2


def test_missing_text_is_a_response_error() -> None:
    client, _fake = _client(lambda _k: SimpleNamespace(text=None), max_retries=0)
    with pytest.raises(LLMResponseError):
        _parse(client)


def test_usage_is_recorded_only_when_recorder_is_provided() -> None:
    events: list[dict[str, Any]] = []
    client, _fake = _client(usage_recorder=events.append)
    _parse(client)
    assert events[0]["kind"] == "llm"
    assert events[0]["model"] == MODEL
    assert events[0]["input_tokens"] == 11
    assert events[0]["output_tokens"] == 7
    assert events[0]["total_tokens"] == 18

    client, _fake = _client()
    _parse(client)


def test_errors_do_not_expose_the_api_key(caplog: pytest.LogCaptureFixture) -> None:
    def handler(_kwargs: dict[str, Any]) -> SimpleNamespace:
        raise _api_error(genai_errors.ClientError, 401)

    client, _fake = _client(handler, max_retries=0)
    with caplog.at_level("WARNING", logger="app.llm.client"):
        with pytest.raises(LLMProviderError) as excinfo:
            _parse(client)
    assert API_KEY not in str(excinfo.value)
    assert API_KEY not in caplog.text


def test_from_settings_passes_gemini_key_and_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "DATABASE_URL", "postgresql://documind:documind@127.0.0.1:5432/documind"
    )
    monkeypatch.setenv("GEMINI_API_KEY", API_KEY)
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "12")
    monkeypatch.setenv("LLM_MAX_RETRIES", "4")

    from app.config import Settings

    client = LLMClient.from_settings(Settings(_env_file=None))
    assert client._api_key == API_KEY
    assert client._timeout_seconds == 12.0
    assert client._max_retries == 4
    assert llm_client.LLMClient is LLMClient


def _rate_limit(retry_delay: str) -> Exception:
    detail = {
        "@type": "type.googleapis.com/google.rpc.RetryInfo",
        "retryDelay": retry_delay,
    }
    return genai_errors.ClientError(
        429, {"error": {"message": "quota", "details": [detail]}}
    )


def test_retry_waits_as_long_as_gemini_asks() -> None:
    errors = iter([_rate_limit("17s")])
    delays: list[float] = []

    def handler(_kwargs: dict[str, Any]) -> SimpleNamespace:
        error = next(errors, None)
        if error is not None:
            raise error
        return _response()

    client, _fake = _client(handler, sleeper=delays.append)
    _parse(client)
    assert delays == [17.0]


def test_very_long_requested_wait_fails_without_retrying() -> None:
    def handler(_kwargs: dict[str, Any]) -> SimpleNamespace:
        raise _rate_limit("3600s")

    client, fake = _client(handler)
    with pytest.raises(LLMProviderError):
        _parse(client)
    assert len(fake.models.calls) == 1


def test_overload_backs_off_exponentially() -> None:
    delays: list[float] = []

    def handler(_kwargs: dict[str, Any]) -> SimpleNamespace:
        raise _api_error(genai_errors.ServerError, 503)

    client, _fake = _client(handler, sleeper=delays.append)
    with pytest.raises(LLMProviderError):
        _parse(client)
    assert delays == [2.0, 4.0]
