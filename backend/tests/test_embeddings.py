from __future__ import annotations

import logging
import math
from types import SimpleNamespace
from typing import Any

import pytest
from app.ingest import embeddings as module
from app.ingest.embeddings import (
    EmbeddingConfigError,
    EmbeddingInputError,
    EmbeddingProviderError,
    EmbeddingResponseError,
    EmbeddingsClient,
)

MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class FakeVector(list):
    def tolist(self) -> list[float]:
        return list(self)


class FakeModel:
    """Stands in for SentenceTransformer so tests never download weights."""

    def __init__(self, *, dimensions: int = 4, error: Exception | None = None) -> None:
        self.dimensions = dimensions
        self.error = error
        self.calls: list[list[str]] = []

    def get_embedding_dimension(self) -> int:
        return self.dimensions

    def encode(self, texts: list[str], **kwargs: Any) -> list[FakeVector]:
        if self.error is not None:
            raise self.error
        assert kwargs["normalize_embeddings"] is True
        self.calls.append(list(texts))
        return [FakeVector([float(len(text))] * self.dimensions) for text in texts]


def _client(**overrides: Any) -> EmbeddingsClient:
    params = {"model": MODEL, "batch_size": 64, "dimensions": 4}
    params.update(overrides)
    return EmbeddingsClient(**params)


@pytest.fixture
def fake_model(monkeypatch: pytest.MonkeyPatch) -> FakeModel:
    model = FakeModel()
    monkeypatch.setattr(module, "_load_model", lambda _name: model)
    return model


def test_embed_texts_batches_and_preserves_order(fake_model: FakeModel) -> None:
    vectors = _client(batch_size=2).embed_texts(["a", "bb", "ccc"])
    assert [vector[0] for vector in vectors] == [1.0, 2.0, 3.0]
    assert fake_model.calls == [["a", "bb"], ["ccc"]]


def test_empty_input_does_not_load_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(module, "_load_model", lambda _name: pytest.fail("loaded"))
    assert _client().embed_texts([]) == ()


@pytest.mark.parametrize("texts", ["alpha", [""], [1]])
def test_embed_texts_rejects_bad_input(texts: Any) -> None:
    with pytest.raises(EmbeddingInputError):
        _client().embed_texts(texts)


def test_embed_texts_requires_embedding_model() -> None:
    with pytest.raises(EmbeddingConfigError, match="EMBEDDING_MODEL"):
        _client(model=" ").embed_texts(["alpha"])


def test_dimension_mismatch_is_a_config_error(fake_model: FakeModel) -> None:
    with pytest.raises(EmbeddingConfigError, match="EMBEDDING_DIMENSIONS"):
        _client(dimensions=8).embed_texts(["alpha"])


def test_model_load_failure_is_a_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(_name: str) -> None:
        raise OSError("no such model")

    monkeypatch.setattr(module, "_load_model", fail)
    with pytest.raises(EmbeddingConfigError, match="could not be loaded"):
        _client().embed_texts(["alpha"])


def test_encode_failure_does_not_log_document_text(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    model = FakeModel(error=RuntimeError("secret payroll text"))
    monkeypatch.setattr(module, "_load_model", lambda _name: model)
    with caplog.at_level(logging.WARNING, logger="app.ingest.embeddings"):
        with pytest.raises(EmbeddingProviderError):
            _client().embed_texts(["secret payroll text"])
    assert "payroll" not in caplog.text


@pytest.mark.parametrize(
    "data",
    [
        [],
        [SimpleNamespace(index=1, embedding=[0.0] * 4)],
        [SimpleNamespace(index=0, embedding=[0.0] * 3)],
        [SimpleNamespace(index=0, embedding=[math.nan] * 4)],
    ],
)
def test_invalid_backend_response_is_rejected(data: list[Any]) -> None:
    backend = SimpleNamespace(
        embeddings=SimpleNamespace(create=lambda **_kwargs: SimpleNamespace(data=data))
    )
    with pytest.raises(EmbeddingResponseError):
        _client(client=backend).embed_texts(["alpha"])
