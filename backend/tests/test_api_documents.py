from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import psycopg
import pytest
from app.api.documents import _read_upload_bytes
from app.db import open_pool
from app.ingest.embeddings import EmbeddingsClient
from app.ingest.errors import PayloadTooLargeError
from app.ingest.models import IngestLimits
from app.ingest.recovery import INTERRUPTED_ERROR_MESSAGE
from app.main import app
from app.repositories import PersistenceError, create_collection, get_default_collection
from app.storage import FileStorage, StorageError, StorageNotFoundError
from fastapi.testclient import TestClient

from tests.pdf_bytes import build_text_pdf

pytestmark = pytest.mark.integration

DIMENSIONS = 1536
MODEL = "text-embedding-3-small"
SAMPLE_MARKDOWN = b"# Auth\n\nTokens expire after 3600 seconds.\n"
FIXTURES = Path(__file__).parent / "fixtures"
INTERNAL_RESPONSE_KEYS = {
    "storage_path",
    "checksum_sha256",
    "ingestion_heartbeat_at",
}


class FakeEmbeddingsAPI:
    def __init__(self, handler: Callable[[dict[str, Any]], Any]) -> None:
        self._handler = handler

    def create(self, **kwargs: Any) -> Any:
        return self._handler(kwargs)


class FakeOpenAI:
    def __init__(self, handler: Callable[[dict[str, Any]], Any]) -> None:
        self.embeddings = FakeEmbeddingsAPI(handler)


def _vector(seed: float) -> list[float]:
    return [seed + (offset * 0.0001) for offset in range(DIMENSIONS)]


def _success_handler(kwargs: dict[str, Any]) -> SimpleNamespace:
    texts = kwargs["input"]
    return SimpleNamespace(
        data=[
            SimpleNamespace(index=index, embedding=_vector(float(index + 1)))
            for index, _text in enumerate(texts)
        ]
    )


def _embeddings(
    handler: Callable[[dict[str, Any]], Any] | None = None,
) -> EmbeddingsClient:
    return EmbeddingsClient(
        api_key="sk-test",
        model=MODEL,
        timeout_seconds=5.0,
        max_retries=0,
        batch_size=64,
        dimensions=DIMENSIONS,
        client=FakeOpenAI(handler if handler is not None else _success_handler),
        sleeper=lambda _delay: None,
    )


@pytest.fixture
def api_client(
    db_conn: psycopg.Connection,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[TestClient, FileStorage, psycopg.Connection]]:
    open_pool()
    storage_root = tmp_path / "uploads"
    storage = FileStorage(storage_root)

    def storage_factory(*_args: object, **_kwargs: object) -> FileStorage:
        return FileStorage(storage_root)

    monkeypatch.setattr("app.ingest.pipeline.FileStorage", storage_factory)
    monkeypatch.setattr("app.api.documents.FileStorage", storage_factory)
    monkeypatch.setattr(
        "app.ingest.pipeline.EmbeddingsClient.from_settings",
        classmethod(lambda cls, *args, **kwargs: _embeddings()),
    )
    with TestClient(app) as client:
        yield client, storage, db_conn


def _upload(
    client: TestClient,
    collection_id: object,
    *,
    filename: str = "guide.md",
    content: bytes = SAMPLE_MARKDOWN,
    content_type: str = "text/markdown",
):
    return client.post(
        f"/api/collections/{collection_id}/documents",
        files={"file": (filename, content, content_type)},
    )


def _ingest_limits(**overrides: object) -> IngestLimits:
    values: dict[str, object] = {
        "max_upload_bytes": 10 * 1024 * 1024,
        "max_pdf_pages": 200,
        "max_extracted_characters": 1_000_000,
        "yaml_max_aliases": 50,
        "yaml_max_depth": 40,
        "yaml_max_nodes": 20_000,
        "yaml_max_expanded_visits": 50_000,
    }
    values.update(overrides)
    return IngestLimits(**values)  # type: ignore[arg-type]


def _patch_limits(monkeypatch: pytest.MonkeyPatch, **overrides: object) -> None:
    limits = _ingest_limits(**overrides)
    monkeypatch.setattr(
        "app.ingest.models.IngestLimits.from_settings",
        classmethod(lambda cls, settings=None: limits),
    )


def _assert_no_internal_keys(value: object) -> None:
    if isinstance(value, dict):
        assert INTERNAL_RESPONSE_KEYS.isdisjoint(value)
        for item in value.values():
            _assert_no_internal_keys(item)
        return
    if isinstance(value, list):
        for item in value:
            _assert_no_internal_keys(item)


def _assert_safe_response(response) -> None:
    assert "postgresql://" not in response.text
    assert "sk-secret" not in response.text
    assert "Traceback" not in response.text
    if response.headers.get("content-type", "").startswith("application/json"):
        _assert_no_internal_keys(response.json())


def test_get_default_collection(
    api_client: tuple[TestClient, FileStorage, psycopg.Connection],
) -> None:
    client, _storage, db_conn = api_client
    default = get_default_collection(connection=db_conn)
    response = client.get("/api/collections/default")
    assert response.status_code == 200
    body = response.json()
    assert body["id"] == str(default.id)
    assert body["slug"] == "default"
    assert body["is_default"] is True
    assert "storage_path" not in body


def test_upload_list_detail_and_status(
    api_client: tuple[TestClient, FileStorage, psycopg.Connection],
) -> None:
    client, storage, db_conn = api_client
    default = get_default_collection(connection=db_conn)

    created = _upload(client, default.id)
    assert created.status_code == 201
    document = created.json()
    assert document["status"] == "ready"
    assert document["filename"] == "guide.md"
    assert document["collection_id"] == str(default.id)
    assert "Tokens expire after 3600 seconds." in document["extracted_text"]
    assert "storage_path" not in document
    assert "checksum_sha256" not in document
    assert "ingestion_heartbeat_at" not in document

    listed = client.get(f"/api/collections/{default.id}/documents")
    assert listed.status_code == 200
    summaries = listed.json()["documents"]
    assert len(summaries) == 1
    assert summaries[0]["id"] == document["id"]
    assert "extracted_text" not in summaries[0]
    assert "storage_path" not in summaries[0]

    detail = client.get(f"/api/collections/{default.id}/documents/{document['id']}")
    assert detail.status_code == 200
    assert detail.json()["extracted_text"] == document["extracted_text"]

    status = client.get(
        f"/api/collections/{default.id}/documents/{document['id']}/status"
    )
    assert status.status_code == 200
    assert status.json() == {
        "id": document["id"],
        "collection_id": str(default.id),
        "status": "ready",
        "error_message": None,
        "updated_at": status.json()["updated_at"],
    }

    stored = db_conn.execute(
        "SELECT storage_path FROM documents WHERE id = %s",
        (document["id"],),
    ).fetchone()
    assert stored is not None
    assert storage.read_bytes(stored[0]) == SAMPLE_MARKDOWN


def test_upload_rejects_unsupported_and_empty_files(
    api_client: tuple[TestClient, FileStorage, psycopg.Connection],
) -> None:
    client, _storage, db_conn = api_client
    default = get_default_collection(connection=db_conn)

    unsupported = _upload(
        client,
        default.id,
        filename="payload.exe",
        content=b"MZ",
        content_type="application/octet-stream",
    )
    assert unsupported.status_code == 415
    assert "storage_path" not in unsupported.text
    assert "postgresql://" not in unsupported.text

    empty = _upload(client, default.id, filename="empty.txt", content=b"")
    assert empty.status_code == 400

    remaining = db_conn.execute(
        "SELECT count(*) FROM documents WHERE collection_id = %s",
        (default.id,),
    ).fetchone()
    assert remaining == (0,)


def test_duplicate_upload_returns_conflict(
    api_client: tuple[TestClient, FileStorage, psycopg.Connection],
) -> None:
    client, _storage, db_conn = api_client
    default = get_default_collection(connection=db_conn)
    first = _upload(client, default.id)
    assert first.status_code == 201
    duplicate = _upload(client, default.id)
    assert duplicate.status_code == 409
    assert "checksum" in duplicate.json()["detail"]


def test_collection_isolation_for_document_reads_and_deletes(
    api_client: tuple[TestClient, FileStorage, psycopg.Connection],
    unique_slug: str,
) -> None:
    client, _storage, db_conn = api_client
    default = get_default_collection(connection=db_conn)
    other = create_collection(unique_slug, "Other", connection=db_conn)
    created = _upload(client, default.id)
    document_id = created.json()["id"]

    missing = client.get(f"/api/collections/{other.id}/documents/{document_id}")
    assert missing.status_code == 404
    status = client.get(f"/api/collections/{other.id}/documents/{document_id}/status")
    assert status.status_code == 404
    deleted = client.delete(f"/api/collections/{other.id}/documents/{document_id}")
    assert deleted.status_code == 404

    still_there = client.get(f"/api/collections/{default.id}/documents/{document_id}")
    assert still_there.status_code == 200
    listed = client.get(f"/api/collections/{other.id}/documents")
    assert listed.status_code == 200
    assert listed.json()["documents"] == []


def test_delete_removes_document_and_original_file(
    api_client: tuple[TestClient, FileStorage, psycopg.Connection],
) -> None:
    client, storage, db_conn = api_client
    default = get_default_collection(connection=db_conn)
    created = _upload(client, default.id)
    document_id = created.json()["id"]
    stored = db_conn.execute(
        "SELECT storage_path FROM documents WHERE id = %s",
        (document_id,),
    ).fetchone()
    assert stored is not None
    storage_path = stored[0]

    deleted = client.delete(f"/api/collections/{default.id}/documents/{document_id}")
    assert deleted.status_code == 204
    missing = client.get(f"/api/collections/{default.id}/documents/{document_id}")
    assert missing.status_code == 404
    remaining = db_conn.execute(
        "SELECT count(*) FROM documents WHERE id = %s",
        (document_id,),
    ).fetchone()
    assert remaining == (0,)
    with pytest.raises(StorageNotFoundError):
        storage.read_bytes(storage_path)


def test_delete_database_failure_keeps_document_and_original_file(
    api_client: tuple[TestClient, FileStorage, psycopg.Connection],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, storage, db_conn = api_client
    default = get_default_collection(connection=db_conn)
    created = _upload(client, default.id)
    document_id = created.json()["id"]
    stored = db_conn.execute(
        "SELECT storage_path FROM documents WHERE id = %s",
        (document_id,),
    ).fetchone()
    assert stored is not None
    storage_path = stored[0]

    def fail_delete(*_args, **_kwargs):
        raise PersistenceError("database delete failed")

    monkeypatch.setattr("app.api.documents.delete_document", fail_delete)
    response = client.delete(f"/api/collections/{default.id}/documents/{document_id}")
    assert response.status_code == 500
    assert response.json()["detail"] == "Document persistence operation failed"
    remaining = db_conn.execute(
        "SELECT status FROM documents WHERE id = %s",
        (document_id,),
    ).fetchone()
    assert remaining == ("ready",)
    assert storage.read_bytes(storage_path) == SAMPLE_MARKDOWN
    detail = client.get(f"/api/collections/{default.id}/documents/{document_id}")
    assert detail.status_code == 200


def test_delete_succeeds_when_original_file_is_already_missing(
    api_client: tuple[TestClient, FileStorage, psycopg.Connection],
) -> None:
    client, storage, db_conn = api_client
    default = get_default_collection(connection=db_conn)
    created = _upload(client, default.id)
    document_id = created.json()["id"]
    stored = db_conn.execute(
        "SELECT storage_path FROM documents WHERE id = %s",
        (document_id,),
    ).fetchone()
    assert stored is not None
    storage.delete(stored[0])

    deleted = client.delete(f"/api/collections/{default.id}/documents/{document_id}")
    assert deleted.status_code == 204
    remaining = db_conn.execute(
        "SELECT count(*) FROM documents WHERE id = %s",
        (document_id,),
    ).fetchone()
    assert remaining == (0,)


def test_delete_file_failure_after_database_delete_leaves_no_live_document(
    api_client: tuple[TestClient, FileStorage, psycopg.Connection],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, storage, db_conn = api_client
    default = get_default_collection(connection=db_conn)
    created = _upload(client, default.id)
    document_id = created.json()["id"]
    stored = db_conn.execute(
        "SELECT storage_path FROM documents WHERE id = %s",
        (document_id,),
    ).fetchone()
    assert stored is not None
    storage_path = stored[0]

    def fail_file_delete(self, _storage_path: str) -> None:
        raise StorageError("Failed to delete stored file")

    monkeypatch.setattr(FileStorage, "delete", fail_file_delete)
    response = client.delete(f"/api/collections/{default.id}/documents/{document_id}")
    assert response.status_code == 500
    assert response.json()["detail"] == "Document storage operation failed"
    remaining = db_conn.execute(
        "SELECT count(*) FROM documents WHERE id = %s",
        (document_id,),
    ).fetchone()
    assert remaining == (0,)
    assert storage.read_bytes(storage_path) == SAMPLE_MARKDOWN
    missing = client.get(f"/api/collections/{default.id}/documents/{document_id}")
    assert missing.status_code == 404


def test_missing_collection_and_document_return_not_found(
    api_client: tuple[TestClient, FileStorage, psycopg.Connection],
) -> None:
    client, _storage, _db_conn = api_client
    missing_collection = uuid4()
    missing_document = uuid4()
    listed = client.get(f"/api/collections/{missing_collection}/documents")
    assert listed.status_code == 404
    detail = client.get(
        f"/api/collections/{missing_collection}/documents/{missing_document}"
    )
    assert detail.status_code == 404


def test_ingestion_failure_returns_safe_error_and_failed_status(
    api_client: tuple[TestClient, FileStorage, psycopg.Connection],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, storage, db_conn = api_client
    default = get_default_collection(connection=db_conn)

    def handler(_kwargs: dict[str, Any]) -> SimpleNamespace:
        raise RuntimeError("provider exploded with sk-secret")

    monkeypatch.setattr(
        "app.ingest.pipeline.EmbeddingsClient.from_settings",
        classmethod(lambda cls, *args, **kwargs: _embeddings(handler)),
    )
    response = _upload(client, default.id)
    assert response.status_code == 502
    assert response.json()["detail"] == "Embedding generation failed"
    assert "sk-secret" not in response.text
    assert "provider exploded" not in response.text

    row = db_conn.execute(
        """
        SELECT id, status, error_message, storage_path
        FROM documents
        WHERE collection_id = %s
        """,
        (default.id,),
    ).fetchone()
    assert row is not None
    document_id, status, error_message, storage_path = row
    assert status == "failed"
    assert error_message == "Embedding generation failed"
    status_response = client.get(
        f"/api/collections/{default.id}/documents/{document_id}/status"
    )
    assert status_response.status_code == 200
    assert status_response.json()["status"] == "failed"
    assert storage.read_bytes(storage_path) == SAMPLE_MARKDOWN


def test_upload_rejects_oversize_file(
    api_client: tuple[TestClient, FileStorage, psycopg.Connection],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _storage, db_conn = api_client
    default = get_default_collection(connection=db_conn)
    monkeypatch.setattr(
        "app.ingest.models.IngestLimits.from_settings",
        classmethod(
            lambda cls, settings=None: cls(
                max_upload_bytes=8,
                max_pdf_pages=200,
                max_extracted_characters=1_000_000,
                yaml_max_aliases=50,
                yaml_max_depth=40,
                yaml_max_nodes=20_000,
                yaml_max_expanded_visits=50_000,
            )
        ),
    )
    response = _upload(
        client,
        default.id,
        filename="notes.txt",
        content=b"too-large-content",
        content_type="text/plain",
    )
    assert response.status_code == 413
    remaining = db_conn.execute(
        "SELECT count(*) FROM documents WHERE collection_id = %s",
        (default.id,),
    ).fetchone()
    assert remaining == (0,)


class _ReadProbe:
    def __init__(self, data: bytes) -> None:
        self._data = data
        self.bytes_read = 0
        self.read_sizes: list[int | None] = []

    def read(self, size: int | None = -1) -> bytes:
        self.read_sizes.append(size)
        if size is None or size < 0:
            chunk = self._data
            self._data = b""
        else:
            chunk = self._data[:size]
            self._data = self._data[size:]
        self.bytes_read += len(chunk)
        return chunk


def test_oversized_upload_read_is_bounded_to_limit_plus_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "app.api.documents.IngestLimits.from_settings",
        classmethod(
            lambda cls, settings=None: cls(
                max_upload_bytes=8,
                max_pdf_pages=200,
                max_extracted_characters=1_000_000,
                yaml_max_aliases=50,
                yaml_max_depth=40,
                yaml_max_nodes=20_000,
                yaml_max_expanded_visits=50_000,
            )
        ),
    )
    probe = _ReadProbe(b"x" * 64)
    upload = type("Upload", (), {"file": probe})()
    with pytest.raises(PayloadTooLargeError):
        _read_upload_bytes(upload)  # type: ignore[arg-type]
    assert probe.read_sizes == [9]
    assert probe.bytes_read == 9
    assert probe.bytes_read < 64


@pytest.mark.parametrize(
    ("filename", "content", "content_type", "expected_text"),
    [
        (
            "guide.md",
            SAMPLE_MARKDOWN,
            "text/markdown",
            "Tokens expire after 3600 seconds.",
        ),
        (
            "notes.txt",
            b"DocuMind stores extracted documentation text.\n",
            "text/plain",
            "DocuMind stores extracted documentation text.",
        ),
        (
            "guide.pdf",
            build_text_pdf(["PDF tokens expire after 3600 seconds."]),
            "application/pdf",
            "PDF tokens expire after 3600 seconds.",
        ),
        (
            "openapi.yaml",
            (FIXTURES / "openapi.yaml").read_bytes(),
            "application/yaml",
            "operationId: listPets",
        ),
        (
            "openapi.yml",
            (FIXTURES / "openapi.yaml").read_bytes(),
            "text/yaml",
            "GET /pets",
        ),
        (
            "openapi.json",
            (FIXTURES / "openapi.json").read_bytes(),
            "application/json",
            "operationId: getItem",
        ),
    ],
)
def test_http_upload_accepts_supported_formats(
    api_client: tuple[TestClient, FileStorage, psycopg.Connection],
    filename: str,
    content: bytes,
    content_type: str,
    expected_text: str,
) -> None:
    client, storage, db_conn = api_client
    default = get_default_collection(connection=db_conn)

    created = _upload(
        client,
        default.id,
        filename=filename,
        content=content,
        content_type=content_type,
    )
    assert created.status_code == 201
    _assert_safe_response(created)
    document = created.json()
    assert document["status"] == "ready"
    assert document["filename"] == filename
    assert expected_text in document["extracted_text"]

    listed = client.get(f"/api/collections/{default.id}/documents")
    detail = client.get(f"/api/collections/{default.id}/documents/{document['id']}")
    status = client.get(
        f"/api/collections/{default.id}/documents/{document['id']}/status"
    )
    assert listed.status_code == 200
    assert detail.status_code == 200
    assert status.status_code == 200
    _assert_safe_response(listed)
    _assert_safe_response(detail)
    _assert_safe_response(status)
    assert listed.json()["documents"][0]["id"] == document["id"]
    assert "extracted_text" not in listed.json()["documents"][0]
    assert detail.json()["extracted_text"] == document["extracted_text"]
    assert status.json()["status"] == "ready"

    stored = db_conn.execute(
        """
        SELECT storage_path, extracted_text
        FROM documents
        WHERE id = %s
        """,
        (document["id"],),
    ).fetchone()
    assert stored is not None
    assert storage.read_bytes(stored[0]) == content
    chunks = db_conn.execute(
        """
        SELECT count(*), count(embedding)
        FROM chunks
        WHERE document_id = %s
        """,
        (document["id"],),
    ).fetchone()
    assert chunks is not None
    assert chunks[0] > 0
    assert chunks[0] == chunks[1]


def test_public_document_responses_hide_internal_fields(
    api_client: tuple[TestClient, FileStorage, psycopg.Connection],
) -> None:
    client, _storage, db_conn = api_client
    default = get_default_collection(connection=db_conn)
    created = _upload(client, default.id)
    document_id = created.json()["id"]

    responses = [
        client.get("/api/collections/default"),
        created,
        client.get(f"/api/collections/{default.id}/documents"),
        client.get(f"/api/collections/{default.id}/documents/{document_id}"),
        client.get(f"/api/collections/{default.id}/documents/{document_id}/status"),
    ]
    for response in responses:
        assert response.status_code in {200, 201}
        _assert_safe_response(response)


def test_same_checksum_is_allowed_in_another_collection(
    api_client: tuple[TestClient, FileStorage, psycopg.Connection],
    unique_slug: str,
) -> None:
    client, _storage, db_conn = api_client
    default = get_default_collection(connection=db_conn)
    other = create_collection(unique_slug, "Other", connection=db_conn)

    first = _upload(client, default.id)
    second = _upload(client, other.id)
    assert first.status_code == 201
    assert second.status_code == 201
    assert first.json()["id"] != second.json()["id"]

    default_list = client.get(f"/api/collections/{default.id}/documents")
    other_list = client.get(f"/api/collections/{other.id}/documents")
    assert [item["id"] for item in default_list.json()["documents"]] == [
        first.json()["id"]
    ]
    assert [item["id"] for item in other_list.json()["documents"]] == [
        second.json()["id"]
    ]


def test_reupload_is_allowed_after_delete_or_failed_ingestion(
    api_client: tuple[TestClient, FileStorage, psycopg.Connection],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _storage, db_conn = api_client
    default = get_default_collection(connection=db_conn)

    created = _upload(client, default.id)
    assert created.status_code == 201
    deleted = client.delete(
        f"/api/collections/{default.id}/documents/{created.json()['id']}"
    )
    assert deleted.status_code == 204
    again = _upload(client, default.id)
    assert again.status_code == 201

    def handler(_kwargs: dict[str, Any]) -> SimpleNamespace:
        raise RuntimeError("provider exploded with sk-secret")

    monkeypatch.setattr(
        "app.ingest.pipeline.EmbeddingsClient.from_settings",
        classmethod(lambda cls, *args, **kwargs: _embeddings(handler)),
    )
    failed = _upload(
        client,
        default.id,
        filename="retry.md",
        content=b"# Retry\n\nFailed ingestions can be uploaded again.\n",
    )
    assert failed.status_code == 502
    _assert_safe_response(failed)

    monkeypatch.setattr(
        "app.ingest.pipeline.EmbeddingsClient.from_settings",
        classmethod(lambda cls, *args, **kwargs: _embeddings()),
    )
    retried = _upload(
        client,
        default.id,
        filename="retry.md",
        content=b"# Retry\n\nFailed ingestions can be uploaded again.\n",
    )
    assert retried.status_code == 201
    assert retried.json()["status"] == "ready"


def test_extraction_failure_returns_safe_error_and_failed_status(
    api_client: tuple[TestClient, FileStorage, psycopg.Connection],
) -> None:
    client, storage, db_conn = api_client
    default = get_default_collection(connection=db_conn)
    response = _upload(
        client,
        default.id,
        filename="blank.txt",
        content=b"   \n",
        content_type="text/plain",
    )
    assert response.status_code == 400
    _assert_safe_response(response)

    row = db_conn.execute(
        """
        SELECT id, status, error_message, storage_path
        FROM documents
        WHERE collection_id = %s
        """,
        (default.id,),
    ).fetchone()
    assert row is not None
    document_id, status, error_message, storage_path = row
    assert status == "failed"
    assert error_message
    status_response = client.get(
        f"/api/collections/{default.id}/documents/{document_id}/status"
    )
    assert status_response.status_code == 200
    assert status_response.json()["status"] == "failed"
    _assert_safe_response(status_response)
    assert storage.read_bytes(storage_path) == b"   \n"


def test_http_api_enforces_configured_parsing_limits(
    api_client: tuple[TestClient, FileStorage, psycopg.Connection],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _storage, db_conn = api_client
    default = get_default_collection(connection=db_conn)

    _patch_limits(monkeypatch, max_pdf_pages=1)
    too_many_pages = _upload(
        client,
        default.id,
        filename="long.pdf",
        content=build_text_pdf(["one", "two"]),
        content_type="application/pdf",
    )
    assert too_many_pages.status_code == 400
    assert "page count" in too_many_pages.json()["detail"]
    _assert_safe_response(too_many_pages)

    _patch_limits(monkeypatch, max_extracted_characters=20)
    too_many_characters = _upload(
        client,
        default.id,
        filename="wide.txt",
        content=b"x" * 40,
        content_type="text/plain",
    )
    assert too_many_characters.status_code == 400
    assert "character count" in too_many_characters.json()["detail"]
    _assert_safe_response(too_many_characters)

    _patch_limits(monkeypatch, yaml_max_aliases=2)
    alias_bomb = _upload(
        client,
        default.id,
        filename="bomb.yaml",
        content=b"a: &a [1]\nb: [*a, *a, *a]\n",
        content_type="application/yaml",
    )
    assert alias_bomb.status_code == 400
    assert "alias" in alias_bomb.json()["detail"]
    _assert_safe_response(alias_bomb)

    _patch_limits(monkeypatch, yaml_max_nodes=8)
    wide_json = _upload(
        client,
        default.id,
        filename="wide.json",
        content=b'{"openapi":"3.0.3","paths":{},"k1":1,"k2":2,"k3":3,"k4":4}',
        content_type="application/json",
    )
    assert wide_json.status_code == 400
    assert "node" in wide_json.json()["detail"]
    _assert_safe_response(wide_json)


def test_invalid_openapi_and_missing_embedding_config_are_rejected(
    api_client: tuple[TestClient, FileStorage, psycopg.Connection],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _storage, db_conn = api_client
    default = get_default_collection(connection=db_conn)

    invalid = _upload(
        client,
        default.id,
        filename="data.json",
        content=b'{"hello":"world"}',
        content_type="application/json",
    )
    assert invalid.status_code == 400
    _assert_safe_response(invalid)

    monkeypatch.setattr(
        "app.ingest.pipeline.EmbeddingsClient.from_settings",
        classmethod(
            lambda cls, *args, **kwargs: EmbeddingsClient(
                api_key="",
                model="",
                timeout_seconds=5.0,
                max_retries=0,
                batch_size=64,
                dimensions=DIMENSIONS,
                client=FakeOpenAI(_success_handler),
                sleeper=lambda _delay: None,
            )
        ),
    )
    missing_config = _upload(
        client,
        default.id,
        filename="needs-key.md",
        content=b"# Needs embeddings\n",
    )
    assert missing_config.status_code == 503
    assert "OPENAI_API_KEY" in missing_config.json()["detail"]
    _assert_safe_response(missing_config)


def test_startup_recovery_is_visible_through_document_status(
    db_conn: psycopg.Connection,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    default = get_default_collection(connection=db_conn)
    document_id = db_conn.execute(
        """
        INSERT INTO documents (
            collection_id, filename, checksum_sha256, status
        )
        VALUES (%s, 'leftover.md', 'startup-http-checksum', 'pending')
        RETURNING id
        """,
        (default.id,),
    ).fetchone()[0]
    db_conn.execute(
        """
        INSERT INTO chunks (collection_id, document_id, ordinal, content)
        VALUES (%s, %s, 0, 'partial chunk')
        """,
        (default.id, document_id),
    )

    storage_root = tmp_path / "uploads"

    def storage_factory(*_args: object, **_kwargs: object) -> FileStorage:
        return FileStorage(storage_root)

    monkeypatch.setattr("app.ingest.pipeline.FileStorage", storage_factory)
    monkeypatch.setattr("app.api.documents.FileStorage", storage_factory)
    monkeypatch.setattr(
        "app.ingest.pipeline.EmbeddingsClient.from_settings",
        classmethod(lambda cls, *args, **kwargs: _embeddings()),
    )

    with TestClient(app) as client:
        status = client.get(
            f"/api/collections/{default.id}/documents/{document_id}/status"
        )
        detail = client.get(f"/api/collections/{default.id}/documents/{document_id}")
        assert status.status_code == 200
        assert status.json()["status"] == "failed"
        assert status.json()["error_message"] == INTERRUPTED_ERROR_MESSAGE
        _assert_safe_response(status)
        _assert_safe_response(detail)

    remaining_chunks = db_conn.execute(
        "SELECT count(*) FROM chunks WHERE document_id = %s",
        (document_id,),
    ).fetchone()
    assert remaining_chunks == (0,)


def test_upload_triggers_runtime_recovery_of_silent_pending_documents(
    api_client: tuple[TestClient, FileStorage, psycopg.Connection],
) -> None:
    client, _storage, db_conn = api_client
    default = get_default_collection(connection=db_conn)
    stale_id = db_conn.execute(
        """
        INSERT INTO documents (
            collection_id, filename, checksum_sha256, status,
            ingestion_heartbeat_at
        )
        VALUES (
            %s, 'stale.md', 'stale-http-checksum', 'pending',
            now() - interval '901 seconds'
        )
        RETURNING id
        """,
        (default.id,),
    ).fetchone()[0]
    fresh_id = db_conn.execute(
        """
        INSERT INTO documents (
            collection_id, filename, checksum_sha256, status,
            ingestion_heartbeat_at
        )
        VALUES (
            %s, 'fresh.md', 'fresh-http-checksum', 'pending', now()
        )
        RETURNING id
        """,
        (default.id,),
    ).fetchone()[0]
    db_conn.execute(
        """
        INSERT INTO chunks (collection_id, document_id, ordinal, content)
        VALUES (%s, %s, 0, 'stale partial')
        """,
        (default.id, stale_id),
    )

    created = _upload(client, default.id)
    assert created.status_code == 201

    stale = client.get(f"/api/collections/{default.id}/documents/{stale_id}/status")
    fresh = client.get(f"/api/collections/{default.id}/documents/{fresh_id}/status")
    assert stale.status_code == 200
    assert stale.json()["status"] == "failed"
    assert stale.json()["error_message"] == INTERRUPTED_ERROR_MESSAGE
    _assert_safe_response(stale)
    assert fresh.status_code == 200
    assert fresh.json()["status"] == "pending"
    remaining_chunks = db_conn.execute(
        "SELECT count(*) FROM chunks WHERE document_id = %s",
        (stale_id,),
    ).fetchone()
    assert remaining_chunks == (0,)
