import pytest
from app.config import Settings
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
