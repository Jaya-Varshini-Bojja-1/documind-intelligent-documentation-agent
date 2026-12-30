"""Local sentence-transformers embeddings for ingestion and retrieval."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any, Protocol

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)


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


class _Backend(Protocol):
    embeddings: _EmbeddingsAPI


@lru_cache(maxsize=2)
def _load_model(name: str) -> Any:
    """Load a model once per process; the first call may download it."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


class _LocalEmbeddings:
    def create(self, *, input: list[str], model: str, dimensions: int) -> Any:
        try:
            loaded = _load_model(model)
        except Exception as exc:
            raise EmbeddingConfigError("Embedding model could not be loaded") from exc
        if loaded.get_embedding_dimension() != dimensions:
            raise EmbeddingConfigError(
                "EMBEDDING_DIMENSIONS does not match the embedding model"
            )
        vectors = loaded.encode(
            input,
            batch_size=len(input),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return {
            "data": [
                {"index": index, "embedding": vector.tolist()}
                for index, vector in enumerate(vectors)
            ]
        }


class _LocalBackend:
    def __init__(self) -> None:
        self.embeddings = _LocalEmbeddings()


class EmbeddingsClient:
    """Generate embeddings with batching and response validation."""

    def __init__(
        self,
        *,
        model: str,
        batch_size: int,
        dimensions: int,
        client: _Backend | None = None,
        usage_recorder: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self._model = model.strip()
        self._batch_size = batch_size
        self._dimensions = dimensions
        self._client = client if client is not None else _LocalBackend()
        self._usage_recorder = usage_recorder

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        client: _Backend | None = None,
        usage_recorder: Callable[[dict[str, Any]], None] | None = None,
    ) -> EmbeddingsClient:
        resolved = settings if settings is not None else get_settings()
        return cls(
            model=resolved.embedding_model,
            batch_size=resolved.embedding_batch_size,
            dimensions=resolved.embedding_dimensions,
            client=client,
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
        if not self._model:
            raise EmbeddingConfigError(
                "EMBEDDING_MODEL is required to generate embeddings. "
                "Set EMBEDDING_MODEL to the approved embedding model and retry."
            )
        if self._batch_size < 1:
            raise EmbeddingConfigError("EMBEDDING_BATCH_SIZE must be at least 1")
        if self._dimensions < 1:
            raise EmbeddingConfigError("EMBEDDING_DIMENSIONS must be at least 1")

    def _embed_batch(self, batch: Sequence[str]) -> list[tuple[float, ...]]:
        started = time.perf_counter()
        try:
            response = self._client.embeddings.create(
                input=list(batch),
                model=self._model,
                dimensions=self._dimensions,
            )
        except EmbeddingError:
            raise
        except Exception as exc:
            logger.warning(
                "Embedding provider request failed",
                extra={"error_type": type(exc).__name__, "batch_size": len(batch)},
            )
            raise EmbeddingProviderError("Embedding provider request failed") from exc
        self._record_usage(
            response=response,
            latency_ms=int((time.perf_counter() - started) * 1000),
        )
        return _validate_embedding_response(
            response,
            expected_count=len(batch),
            dimensions=self._dimensions,
        )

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
