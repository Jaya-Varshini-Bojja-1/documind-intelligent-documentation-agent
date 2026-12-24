from __future__ import annotations

import logging
import math
from collections.abc import Callable, Sequence
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from app.ingest.embeddings import (
    EmbeddingConfigError,
    EmbeddingInputError,
    EmbeddingProviderError,
    EmbeddingResponseError,
    EmbeddingsClient,
)
from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    RateLimitError,
)

DIMENSIONS = 4
MODEL = "text-embedding-3-small"
API_KEY = "sk-test-secret-key"


class FakeEmbeddingsAPI:
    def __init__(self, handler: Callable[[dict[str, Any]], Any]) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self._handler(kwargs)


class FakeOpenAI:
    def __init__(self, handler: Callable[[dict[str, Any]], Any]) -> None:
        self.embeddings = FakeEmbeddingsAPI(handler)


def _vector(seed: float, dimensions: int = DIMENSIONS) -> list[float]:
    return [seed + (offset * 0.01) for offset in range(dimensions)]


def _item(index: int, embedding: Sequence[float]) -> SimpleNamespace:
    return SimpleNamespace(index=index, embedding=list(embedding))


def _response(items: Sequence[Any]) -> SimpleNamespace:
    return SimpleNamespace(data=list(items))


def _success_handler(kwargs: dict[str, Any]) -> SimpleNamespace:
    texts = kwargs["input"]
    return _response(
        [_item(index, _vector(float(index + 1))) for index, _text in enumerate(texts)]
    )


def _client(
    handler: Callable[[dict[str, Any]], Any] | None = None,
    **overrides: Any,
) -> tuple[EmbeddingsClient, FakeOpenAI]:
    fake = FakeOpenAI(handler if handler is not None else _success_handler)
    params = {
        "api_key": API_KEY,
        "model": MODEL,
        "timeout_seconds": 5.0,
        "max_retries": 2,
        "batch_size": 64,
        "dimensions": DIMENSIONS,
        "client": fake,
        "sleeper": lambda _delay: None,
    }
    params.update(overrides)
    return EmbeddingsClient(**params), fake


def _status_error(cls: type[Exception], status_code: int) -> Exception:
    request = httpx.Request("POST", "https://api.openai.com/v1/embeddings")
    response = httpx.Response(status_code, request=request)
    return cls("provider failure", response=response, body=None)


def test_embed_texts_returns_validated_embeddings() -> None:
    client, fake = _client()
    vectors = client.embed_texts(["alpha", "beta"])
    assert len(vectors) == 2
    assert vectors[0] == tuple(_vector(1.0))
    assert vectors[1] == tuple(_vector(2.0))
    assert fake.embeddings.calls[0]["model"] == MODEL
    assert fake.embeddings.calls[0]["dimensions"] == DIMENSIONS
    assert fake.embeddings.calls[0]["input"] == ["alpha", "beta"]
    assert fake.embeddings.calls[0]["encoding_format"] == "float"


def test_embed_texts_batches_without_exceeding_configured_size() -> None:
    client, fake = _client(batch_size=2)
    texts = ["one", "two", "three", "four", "five"]
    vectors = client.embed_texts(texts)
    assert len(vectors) == 5
    assert [call["input"] for call in fake.embeddings.calls] == [
        ["one", "two"],
        ["three", "four"],
        ["five"],
    ]
    assert all(len(call["input"]) <= 2 for call in fake.embeddings.calls)


def test_embed_texts_preserves_input_order_across_batches_and_indexes() -> None:
    def handler(kwargs: dict[str, Any]) -> SimpleNamespace:
        texts = kwargs["input"]
        items = [
            _item(index, _vector(float(ord(text[0]))))
            for index, text in enumerate(texts)
        ]
        return _response(list(reversed(items)))

    client, _fake = _client(handler, batch_size=2)
    vectors = client.embed_texts(["alpha", "beta", "gamma"])
    assert [vector[0] for vector in vectors] == [
        float(ord("a")),
        float(ord("b")),
        float(ord("g")),
    ]


def test_embed_texts_requires_api_key() -> None:
    client, fake = _client(api_key="  ")
    with pytest.raises(EmbeddingConfigError, match="OPENAI_API_KEY"):
        client.embed_texts(["alpha"])
    assert fake.embeddings.calls == []


def test_embed_texts_requires_embedding_model() -> None:
    client, fake = _client(model="")
    with pytest.raises(EmbeddingConfigError, match="EMBEDDING_MODEL"):
        client.embed_texts(["alpha"])
    assert fake.embeddings.calls == []


def test_embed_texts_rejects_empty_input_strings() -> None:
    client, fake = _client()
    with pytest.raises(EmbeddingInputError, match="empty"):
        client.embed_texts(["alpha", ""])
    assert fake.embeddings.calls == []


def test_embed_texts_returns_empty_tuple_for_no_inputs() -> None:
    client, fake = _client(api_key="", model="")
    assert client.embed_texts([]) == ()
    assert fake.embeddings.calls == []


@pytest.mark.parametrize(
    "response",
    [
        SimpleNamespace(data=None),
        _response([_item(0, _vector(1.0))]),
        _response(
            [
                SimpleNamespace(embedding=_vector(1.0)),
                _item(1, _vector(2.0)),
            ]
        ),
        _response([_item(0, _vector(1.0)), _item(0, _vector(2.0))]),
        _response([_item(0, _vector(1.0)), _item(2, _vector(2.0))]),
        _response(
            [
                _item(0, _vector(1.0)),
                _item(1, _vector(2.0)),
                _item(2, _vector(3.0)),
            ]
        ),
    ],
)
def test_embed_texts_rejects_malformed_responses(response: SimpleNamespace) -> None:
    client, _fake = _client(lambda _kwargs: response)
    with pytest.raises(EmbeddingResponseError):
        client.embed_texts(["alpha", "beta"])


def test_embed_texts_rejects_incorrect_dimensions() -> None:
    response = _response(
        [
            _item(0, _vector(1.0, dimensions=DIMENSIONS - 1)),
            _item(1, _vector(2.0)),
        ]
    )
    client, _fake = _client(lambda _kwargs: response)
    with pytest.raises(EmbeddingResponseError, match="dimensions"):
        client.embed_texts(["alpha", "beta"])


@pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf, "0.1", True])
def test_embed_texts_rejects_non_finite_or_non_numeric_values(
    bad_value: object,
) -> None:
    embedding = _vector(1.0)
    embedding[2] = bad_value  # type: ignore[assignment]
    response = _response([_item(0, embedding), _item(1, _vector(2.0))])
    client, _fake = _client(lambda _kwargs: response)
    with pytest.raises(EmbeddingResponseError, match="finite"):
        client.embed_texts(["alpha", "beta"])


def test_embed_texts_rejects_overflowing_numeric_values() -> None:
    embedding = _vector(1.0)
    embedding[2] = 10**10000  # type: ignore[assignment]
    response = _response([_item(0, embedding), _item(1, _vector(2.0))])
    client, _fake = _client(lambda _kwargs: response)
    with pytest.raises(EmbeddingResponseError, match="finite"):
        client.embed_texts(["alpha", "beta"])


def test_embed_texts_does_not_retry_permanent_client_errors() -> None:
    def handler(_kwargs: dict[str, Any]) -> SimpleNamespace:
        raise _status_error(AuthenticationError, 401)

    client, fake = _client(handler, max_retries=3)
    with pytest.raises(EmbeddingProviderError, match="provider request failed"):
        client.embed_texts(["alpha"])
    assert len(fake.embeddings.calls) == 1


def test_embed_texts_does_not_retry_bad_request_errors() -> None:
    def handler(_kwargs: dict[str, Any]) -> SimpleNamespace:
        raise _status_error(BadRequestError, 400)

    client, fake = _client(handler, max_retries=3)
    with pytest.raises(EmbeddingProviderError):
        client.embed_texts(["alpha"])
    assert len(fake.embeddings.calls) == 1


def test_embed_texts_retries_transient_provider_failures_then_succeeds() -> None:
    attempts = {"count": 0}

    def handler(kwargs: dict[str, Any]) -> SimpleNamespace:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise _status_error(InternalServerError, 500)
        if attempts["count"] == 2:
            raise _status_error(RateLimitError, 429)
        return _success_handler(kwargs)

    delays: list[float] = []
    client, fake = _client(handler, max_retries=3, sleeper=delays.append)
    vectors = client.embed_texts(["alpha"])
    assert vectors == (tuple(_vector(1.0)),)
    assert len(fake.embeddings.calls) == 3
    assert delays == [0.5, 1.0]


def test_embed_texts_with_zero_retries_makes_one_request_without_sleeping() -> None:
    delays: list[float] = []

    def success_handler(kwargs: dict[str, Any]) -> SimpleNamespace:
        return _success_handler(kwargs)

    success_client, success_fake = _client(
        success_handler,
        max_retries=0,
        sleeper=delays.append,
    )
    vectors = success_client.embed_texts(["alpha"])
    assert vectors == (tuple(_vector(1.0)),)
    assert len(success_fake.embeddings.calls) == 1
    assert delays == []

    def failing_handler(_kwargs: dict[str, Any]) -> SimpleNamespace:
        raise _status_error(InternalServerError, 500)

    failing_client, failing_fake = _client(
        failing_handler,
        max_retries=0,
        sleeper=delays.append,
    )
    with pytest.raises(EmbeddingProviderError):
        failing_client.embed_texts(["alpha"])
    assert len(failing_fake.embeddings.calls) == 1
    assert delays == []


def test_embed_texts_stops_after_configured_retry_limit() -> None:
    def handler(_kwargs: dict[str, Any]) -> SimpleNamespace:
        raise _status_error(InternalServerError, 500)

    client, fake = _client(handler, max_retries=2)
    with pytest.raises(EmbeddingProviderError):
        client.embed_texts(["alpha"])
    assert len(fake.embeddings.calls) == 3


def test_embed_texts_retries_timeouts_and_connection_errors() -> None:
    request = httpx.Request("POST", "https://api.openai.com/v1/embeddings")
    errors = [
        APITimeoutError(request),
        APIConnectionError(request=request),
    ]

    def handler(kwargs: dict[str, Any]) -> SimpleNamespace:
        if errors:
            raise errors.pop(0)
        return _success_handler(kwargs)

    client, fake = _client(handler, max_retries=3)
    vectors = client.embed_texts(["alpha"])
    assert len(vectors) == 1
    assert len(fake.embeddings.calls) == 3


def test_embed_texts_does_not_retry_invalid_provider_payloads() -> None:
    client, fake = _client(lambda _kwargs: SimpleNamespace(data=None), max_retries=3)
    with pytest.raises(EmbeddingResponseError):
        client.embed_texts(["alpha"])
    assert len(fake.embeddings.calls) == 1


def test_embed_texts_logs_failures_without_secrets_or_document_contents(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_text = "confidential chunk about payroll tokens"

    def handler(_kwargs: dict[str, Any]) -> SimpleNamespace:
        raise _status_error(AuthenticationError, 401)

    client, _fake = _client(handler, max_retries=1)
    with caplog.at_level(logging.WARNING, logger="app.ingest.embeddings"):
        with pytest.raises(EmbeddingProviderError):
            client.embed_texts([secret_text])
    logged = caplog.text
    assert API_KEY not in logged
    assert secret_text not in logged
    assert "payroll" not in logged


def test_from_settings_uses_configured_embedding_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "DATABASE_URL",
        "postgresql://documind:documind@127.0.0.1:5432/documind",
    )
    monkeypatch.setenv("OPENAI_API_KEY", API_KEY)
    monkeypatch.setenv("EMBEDDING_MODEL", MODEL)
    monkeypatch.setenv("EMBEDDING_TIMEOUT_SECONDS", "12")
    monkeypatch.setenv("EMBEDDING_MAX_RETRIES", "4")
    monkeypatch.setenv("EMBEDDING_BATCH_SIZE", "2")
    monkeypatch.setenv("EMBEDDING_DIMENSIONS", str(DIMENSIONS))

    from app.config import Settings

    fake = FakeOpenAI(_success_handler)
    client = EmbeddingsClient.from_settings(
        Settings(_env_file=None),
        client=fake,
        sleeper=lambda _delay: None,
    )
    vectors = client.embed_texts(["one", "two", "three"])
    assert len(vectors) == 3
    assert [call["input"] for call in fake.embeddings.calls] == [
        ["one", "two"],
        ["three"],
    ]
    assert fake.embeddings.calls[0]["timeout"] == 12.0
    assert fake.embeddings.calls[0]["model"] == MODEL
