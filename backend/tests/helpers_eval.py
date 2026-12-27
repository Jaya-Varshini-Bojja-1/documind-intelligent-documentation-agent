from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

from app.ingest.embeddings import EmbeddingsClient

DIMENSIONS = 1536
MODEL = "text-embedding-3-small"


class FakeEmbeddingsAPI:
    def __init__(self, handler: Callable[[dict[str, Any]], Any]) -> None:
        self._handler = handler

    def create(self, **kwargs: Any) -> Any:
        return self._handler(kwargs)


class FakeOpenAI:
    def __init__(self, handler: Callable[[dict[str, Any]], Any]) -> None:
        self.embeddings = FakeEmbeddingsAPI(handler)


def axis_vector(axis: int = 0) -> list[float]:
    values = [0.0] * DIMENSIONS
    values[axis] = 1.0
    return values


def fake_embeddings() -> EmbeddingsClient:
    def handler(kwargs: dict[str, Any]) -> SimpleNamespace:
        texts = kwargs["input"]
        return SimpleNamespace(
            data=[
                SimpleNamespace(index=index, embedding=axis_vector(0))
                for index, _text in enumerate(texts)
            ]
        )

    return EmbeddingsClient(
        api_key="sk-test",
        model=MODEL,
        timeout_seconds=5.0,
        max_retries=0,
        batch_size=64,
        dimensions=DIMENSIONS,
        client=FakeOpenAI(handler),
        sleeper=lambda _delay: None,
    )
