from functools import lru_cache
from pathlib import Path

from pydantic import Field, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables and .env files."""

    model_config = SettingsConfigDict(
        env_file=(REPO_ROOT / ".env", Path(".env")),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = Field(min_length=1)
    db_pool_min_size: int = Field(default=1, ge=1)
    db_pool_max_size: int = Field(default=5, ge=1)
    documind_cors_origins: str = "http://localhost:5173"
    openai_api_key: str = ""
    embedding_model: str = ""
    llm_fast_model: str = ""
    llm_answer_model: str = ""
    llm_judge_model: str = ""

    @field_validator("database_url")
    @classmethod
    def validate_database_url(cls, value: str) -> str:
        normalized = value.strip()
        lowered = normalized.lower()
        if not normalized:
            raise ValueError("DATABASE_URL is required")
        if lowered.startswith("sqlite"):
            raise ValueError(
                "SQLite URLs are not supported; DATABASE_URL must use PostgreSQL"
            )
        if not (
            lowered.startswith("postgresql://") or lowered.startswith("postgres://")
        ):
            raise ValueError("DATABASE_URL must be a PostgreSQL URL")
        return normalized

    @field_validator("db_pool_max_size")
    @classmethod
    def validate_pool_sizes(cls, value: int, info: ValidationInfo) -> int:
        min_size = info.data.get("db_pool_min_size", 1)
        if value < min_size:
            raise ValueError("DB_POOL_MAX_SIZE must be >= DB_POOL_MIN_SIZE")
        return value

    @property
    def cors_origins(self) -> list[str]:
        return [
            origin.strip()
            for origin in self.documind_cors_origins.split(",")
            if origin.strip()
        ]


@lru_cache
def get_settings() -> Settings:
    return Settings()
