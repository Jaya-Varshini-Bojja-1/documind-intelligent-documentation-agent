from pathlib import Path

import pytest
from app.config import DEFAULT_UPLOAD_DIR, Settings
from pydantic import ValidationError


def test_settings_require_database_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_settings_reject_sqlite_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "sqlite:///tmp/documind.db")
    with pytest.raises(ValidationError, match="SQLite"):
        Settings(_env_file=None)


def test_settings_accept_postgres_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "DATABASE_URL",
        "postgresql://documind:documind@127.0.0.1:5432/documind",
    )
    settings = Settings(_env_file=None)
    assert settings.database_url.startswith("postgresql://")
    assert settings.cors_origins == ["http://localhost:5173"]
    assert settings.llm_fast_model == ""
    assert settings.llm_answer_model == ""
    assert settings.llm_judge_model == ""
    assert settings.db_pool_min_size == 1
    assert settings.db_pool_max_size == 5
    assert settings.openai_api_key == ""
    assert settings.embedding_model == ""
    assert settings.upload_dir == DEFAULT_UPLOAD_DIR.resolve()
    assert settings.max_upload_bytes == 10 * 1024 * 1024
    assert settings.max_pdf_pages == 200
    assert settings.max_extracted_characters == 1_000_000
    assert settings.yaml_max_aliases == 50
    assert settings.yaml_max_depth == 40
    assert settings.yaml_max_nodes == 20_000
    assert settings.yaml_max_expanded_visits == 50_000
    assert settings.pending_heartbeat_timeout_seconds == 15 * 60
    assert settings.embedding_timeout_seconds == 30.0
    assert settings.embedding_max_retries == 3
    assert settings.embedding_batch_size == 64
    assert settings.embedding_dimensions == 1536


def test_settings_reject_inverted_pool_sizes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "DATABASE_URL",
        "postgresql://documind:documind@127.0.0.1:5432/documind",
    )
    monkeypatch.setenv("DB_POOL_MIN_SIZE", "4")
    monkeypatch.setenv("DB_POOL_MAX_SIZE", "2")
    with pytest.raises(ValidationError, match="DB_POOL_MAX_SIZE"):
        Settings(_env_file=None)


def test_settings_resolve_relative_upload_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(
        "DATABASE_URL",
        "postgresql://documind:documind@127.0.0.1:5432/documind",
    )
    monkeypatch.setenv("UPLOAD_DIR", "custom-uploads")
    settings = Settings(_env_file=None)
    expected = (DEFAULT_UPLOAD_DIR.parent / "custom-uploads").resolve()
    assert settings.upload_dir == expected

    absolute = tmp_path / "absolute-uploads"
    monkeypatch.setenv("UPLOAD_DIR", str(absolute))
    settings = Settings(_env_file=None)
    assert settings.upload_dir == absolute.resolve()


def test_settings_reject_invalid_m2_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "DATABASE_URL",
        "postgresql://documind:documind@127.0.0.1:5432/documind",
    )
    monkeypatch.setenv("MAX_UPLOAD_BYTES", "0")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)

    monkeypatch.setenv("MAX_UPLOAD_BYTES", "10485760")
    monkeypatch.setenv("EMBEDDING_TIMEOUT_SECONDS", "0")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)

    monkeypatch.setenv("EMBEDDING_TIMEOUT_SECONDS", "30")
    monkeypatch.setenv("EMBEDDING_MAX_RETRIES", "0")
    settings = Settings(_env_file=None)
    assert settings.embedding_max_retries == 0

    monkeypatch.setenv("EMBEDDING_MAX_RETRIES", "-1")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)

    monkeypatch.setenv("EMBEDDING_MAX_RETRIES", "3")
    monkeypatch.setenv("PENDING_HEARTBEAT_TIMEOUT_SECONDS", "0")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_settings_keep_openai_key_optional(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "DATABASE_URL",
        "postgresql://documind:documind@127.0.0.1:5432/documind",
    )
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    settings = Settings(_env_file=None)
    assert settings.openai_api_key == ""
