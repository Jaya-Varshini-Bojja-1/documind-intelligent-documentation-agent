"""OpenAI embeddings client for ingestion and later retrieval."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Sequence
from typing import Any, Protocol

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
    RateLimitError,
)

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS_CODES = frozenset({408, 409, 429})
_MAX_BACKOFF_SECONDS = 8.0


class EmbeddingError(Exception):
    """Base error for embedding configuration, provider, and response failures."""


class EmbeddingConfigError(EmbeddingError):
    """Raised when embeddings are requested without a usable key or model."""


class EmbeddingInputError(EmbeddingError):
    """Raised when embedding input is empty or otherwise unusable."""


class EmbeddingProviderError(EmbeddingError):
    """Raised when the embedding provider fails after retries are exhausted."""


class EmbeddingResponseError(EmbeddingError):
    """Raised when a provider response fails validation."""


class _EmbeddingsAPI(Protocol):
    def create(self, **kwargs: Any) -> Any: ...


class _OpenAIClient(Protocol):
    embeddings: _EmbeddingsAPI


class EmbeddingsClient:
    """Generate embeddings with batching, retries, and response validation."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        timeout_seconds: float,
        max_retries: int,
        batch_size: int,
        dimensions: int,
        client: _OpenAIClient | None = None,
        sleeper: Callable[[float], None] | None = None,
        usage_recorder: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self._api_key = api_key.strip()
        self._model = model.strip()
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._batch_size = batch_size
        self._dimensions = dimensions
        self._client = client
        self._sleeper = sleeper if sleeper is not None else time.sleep
        self._usage_recorder = usage_recorder

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        client: _OpenAIClient | None = None,
        sleeper: Callable[[float], None] | None = None,
        usage_recorder: Callable[[dict[str, Any]], None] | None = None,
    ) -> EmbeddingsClient:
        resolved = settings if settings is not None else get_settings()
        return cls(
            api_key=resolved.openai_api_key,
            model=resolved.embedding_model,
            timeout_seconds=resolved.embedding_timeout_seconds,
            max_retries=resolved.embedding_max_retries,
            batch_size=resolved.embedding_batch_size,
            dimensions=resolved.embedding_dimensions,
            client=client,
            sleeper=sleeper,
            usage_recorder=usage_recorder,
        )

    def embed_texts(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        """Return one embedding per input text, preserving input order."""
        normalized = _normalize_texts(texts)
        if not normalized:
            return ()
        self._require_configuration()
        vectors: list[tuple[float, ...]] = []
        for start in range(0, len(normalized), self._batch_size):
            batch = normalized[start : start + self._batch_size]
            vectors.extend(self._embed_batch(batch))
        return tuple(vectors)

    def _require_configuration(self) -> None:
        if not self._api_key:
            raise EmbeddingConfigError(
                "OPENAI_API_KEY is required to generate embeddings. "
                "Set OPENAI_API_KEY in the environment and retry."
            )
        if not self._model:
            raise EmbeddingConfigError(
                "EMBEDDING_MODEL is required to generate embeddings. "
                "Set EMBEDDING_MODEL to the approved embedding model and retry."
            )
        if self._batch_size < 1:
            raise EmbeddingConfigError("EMBEDDING_BATCH_SIZE must be at least 1")
        if self._dimensions < 1:
            raise EmbeddingConfigError("EMBEDDING_DIMENSIONS must be at least 1")
        if self._max_retries < 0:
            raise EmbeddingConfigError("EMBEDDING_MAX_RETRIES must be at least 0")
        if self._timeout_seconds <= 0:
            raise EmbeddingConfigError(
                "EMBEDDING_TIMEOUT_SECONDS must be greater than 0"
            )

    def _embed_batch(self, batch: Sequence[str]) -> list[tuple[float, ...]]:
        started = time.perf_counter()
        response = self._create_with_retries(batch)
        self._record_usage(
            response=response,
            latency_ms=int((time.perf_counter() - started) * 1000),
        )
        return _validate_embedding_response(
            response,
            expected_count=len(batch),
            dimensions=self._dimensions,
        )

    def _create_with_retries(self, batch: Sequence[str]) -> Any:
        client = self._get_client()
        attempts = 1 + self._max_retries
        last_error: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
                return client.embeddings.create(
                    input=list(batch),
                    model=self._model,
                    dimensions=self._dimensions,
                    encoding_format="float",
                    timeout=self._timeout_seconds,
                )
            except Exception as exc:
                last_error = exc
                retryable = _is_retryable(exc)
                if not retryable or attempt >= attempts:
                    logger.warning(
                        "Embedding provider request failed",
                        extra={
                            "attempt": attempt,
                            "retryable": retryable,
                            "error_type": type(exc).__name__,
                            "status_code": getattr(exc, "status_code", None),
                            "batch_size": len(batch),
                        },
                    )
                    raise EmbeddingProviderError(
                        "Embedding provider request failed"
                    ) from exc
                delay = min(0.5 * (2 ** (attempt - 1)), _MAX_BACKOFF_SECONDS)
                logger.warning(
                    "Embedding provider request failed; retrying",
                    extra={
                        "attempt": attempt,
                        "max_attempts": attempts,
                        "error_type": type(exc).__name__,
                        "status_code": getattr(exc, "status_code", None),
                        "batch_size": len(batch),
                    },
                )
                self._sleeper(delay)
        raise EmbeddingProviderError(
            "Embedding provider request failed"
        ) from last_error

    def _record_usage(self, *, response: Any, latency_ms: int) -> None:
        if self._usage_recorder is None:
            return
        usage = _field(response, "usage")
        self._usage_recorder(
            {
                "kind": "embedding",
                "model": self._model,
                "schema_name": "embedding",
                "input_tokens": _optional_token_count(
                    usage, "prompt_tokens", "input_tokens", "total_tokens"
                ),
                "output_tokens": None,
                "total_tokens": _optional_token_count(usage, "total_tokens"),
                "latency_ms": latency_ms,
            }
        )

    def _get_client(self) -> _OpenAIClient:
        if self._client is None:
            self._client = OpenAI(
                api_key=self._api_key,
                timeout=self._timeout_seconds,
                max_retries=0,
            )
        return self._client


def _normalize_texts(texts: Sequence[str]) -> tuple[str, ...]:
    if isinstance(texts, (str, bytes)):
        raise EmbeddingInputError("Embedding input must be a sequence of strings")
    normalized: list[str] = []
    for index, text in enumerate(texts):
        if not isinstance(text, str):
            raise EmbeddingInputError(
                f"Embedding input at index {index} must be a string"
            )
        if text == "":
            raise EmbeddingInputError(f"Embedding input at index {index} is empty")
        normalized.append(text)
    return tuple(normalized)


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, (APITimeoutError, APIConnectionError, RateLimitError)):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code in _RETRYABLE_STATUS_CODES or exc.status_code >= 500
    return False


def _validate_embedding_response(
    response: Any,
    *,
    expected_count: int,
    dimensions: int,
) -> list[tuple[float, ...]]:
    data = _response_data(response)
    if len(data) != expected_count:
        raise EmbeddingResponseError(
            "Embedding response count does not match the request batch size"
        )

    ordered: list[tuple[float, ...] | None] = [None] * expected_count
    seen_indexes: set[int] = set()
    for item in data:
        index = _item_index(item)
        if index in seen_indexes:
            raise EmbeddingResponseError(
                "Embedding response contains a duplicate index"
            )
        if index < 0 or index >= expected_count:
            raise EmbeddingResponseError("Embedding response index is out of range")
        seen_indexes.add(index)
        ordered[index] = _item_embedding(item, dimensions=dimensions)

    if any(vector is None for vector in ordered):
        raise EmbeddingResponseError(
            "Embedding response is missing one or more indexes"
        )
    return [vector for vector in ordered if vector is not None]


def _response_data(response: Any) -> Sequence[Any]:
    data = _field(response, "data")
    if data is None:
        raise EmbeddingResponseError("Embedding response is missing data")
    if isinstance(data, (str, bytes)) or not isinstance(data, Sequence):
        raise EmbeddingResponseError("Embedding response data must be a sequence")
    return data


def _item_index(item: Any) -> int:
    if not hasattr(item, "index") and not (isinstance(item, dict) and "index" in item):
        raise EmbeddingResponseError("Embedding response item is missing an index")
    index = _field(item, "index")
    if isinstance(index, bool) or not isinstance(index, int):
        raise EmbeddingResponseError("Embedding response index must be an integer")
    return index


def _item_embedding(item: Any, *, dimensions: int) -> tuple[float, ...]:
    embedding = _field(item, "embedding")
    if embedding is None:
        raise EmbeddingResponseError("Embedding response item is missing an embedding")
    if isinstance(embedding, (str, bytes)) or not isinstance(embedding, Sequence):
        raise EmbeddingResponseError("Embedding values must be a sequence of numbers")
    if len(embedding) != dimensions:
        raise EmbeddingResponseError(
            "Embedding dimensions do not match EMBEDDING_DIMENSIONS"
        )

    values: list[float] = []
    for value in embedding:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise EmbeddingResponseError("Embedding values must be finite numbers")
        try:
            number = float(value)
        except (OverflowError, ValueError, TypeError) as exc:
            raise EmbeddingResponseError(
                "Embedding values must be finite numbers"
            ) from exc
        if not math.isfinite(number):
            raise EmbeddingResponseError("Embedding values must be finite numbers")
        values.append(number)
    return tuple(values)


def _optional_token_count(usage: Any, *names: str) -> int | None:
    if usage is None:
        return None
    for name in names:
        value = _field(usage, name)
        if isinstance(value, bool) or not isinstance(value, int):
            continue
        if value < 0:
            return None
        return value
    return None


def _field(obj: Any, name: str) -> Any:
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)
