from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

from app.ingest.embeddings import EmbeddingsClient

DIMENSIONS = 384
MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class FakeEmbeddingsAPI:
    def __init__(self, handler: Callable[[dict[str, Any]], Any]) -> None:
        self._handler = handler

    def create(self, **kwargs: Any) -> Any:
        return self._handler(kwargs)


class FakeEmbeddingBackend:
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
        model=MODEL,
        batch_size=64,
        dimensions=DIMENSIONS,
        client=FakeEmbeddingBackend(handler),
    )
