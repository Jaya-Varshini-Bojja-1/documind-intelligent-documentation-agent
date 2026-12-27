from functools import lru_cache
from pathlib import Path

from pydantic import Field, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_UPLOAD_DIR = REPO_ROOT / "uploads"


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
    upload_dir: Path = DEFAULT_UPLOAD_DIR
    max_upload_bytes: int = Field(default=10 * 1024 * 1024, ge=1)
    max_pdf_pages: int = Field(default=200, ge=1)
    max_extracted_characters: int = Field(default=1_000_000, ge=1)
    yaml_max_aliases: int = Field(default=50, ge=1)
    yaml_max_depth: int = Field(default=40, ge=1)
    yaml_max_nodes: int = Field(default=20_000, ge=1)
    yaml_max_expanded_visits: int = Field(default=50_000, ge=1)
    pending_heartbeat_timeout_seconds: int = Field(default=15 * 60, ge=1)
    embedding_timeout_seconds: float = Field(default=30.0, gt=0)
    embedding_max_retries: int = Field(default=3, ge=0)
    embedding_batch_size: int = Field(default=64, ge=1)
    embedding_dimensions: int = Field(default=1536, ge=1)
    retrieval_fts_candidate_limit: int = Field(default=40, ge=1)
    retrieval_vector_candidate_limit: int = Field(default=40, ge=1)
    retrieval_result_limit: int = Field(default=8, ge=1)
    retrieval_max_query_characters: int = Field(default=2000, ge=1)
    llm_timeout_seconds: float = Field(default=30.0, gt=0)
    llm_max_retries: int = Field(default=2, ge=0)
    ask_max_question_characters: int = Field(default=2000, ge=1)
    agent_max_retrieval_attempts: int = Field(default=2, ge=1, le=3)
    agent_max_repair_attempts: int = Field(default=1, ge=0, le=1)
    agent_graph_recursion_limit: int = Field(default=16, ge=1)
    agent_max_evidence_characters: int = Field(default=12_000, ge=1)
    eval_corpus_dir: Path = REPO_ROOT / "evaluation" / "corpus"
    eval_dataset_path: Path = REPO_ROOT / "evaluation" / "dataset" / "questions.jsonl"
    eval_manifest_path: Path = REPO_ROOT / "evaluation" / "dataset" / "manifest.json"
    eval_runs_dir: Path = REPO_ROOT / "evaluation" / "runs"
    eval_rerank_candidate_limit: int = Field(default=20, ge=1)
    eval_question_timeout_seconds: float = Field(default=120.0, gt=0)
    eval_price_embedding_input_per_million: float | None = None
    eval_price_fast_input_per_million: float | None = None
    eval_price_fast_output_per_million: float | None = None
    eval_price_answer_input_per_million: float | None = None
    eval_price_answer_output_per_million: float | None = None
    eval_price_judge_input_per_million: float | None = None
    eval_price_judge_output_per_million: float | None = None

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

    @field_validator("upload_dir")
    @classmethod
    def validate_upload_dir(cls, value: Path) -> Path:
        path = Path(value)
        if not str(path).strip():
            raise ValueError("UPLOAD_DIR is required")
        if not path.is_absolute():
            path = REPO_ROOT / path
        return path.resolve()

    @field_validator(
        "eval_corpus_dir",
        "eval_dataset_path",
        "eval_manifest_path",
        "eval_runs_dir",
    )
    @classmethod
    def validate_eval_path(cls, value: Path) -> Path:
        path = Path(value)
        if not str(path).strip():
            raise ValueError("Evaluation paths must not be empty")
        if not path.is_absolute():
            path = REPO_ROOT / path
        return path.resolve()

    @field_validator(
        "eval_price_embedding_input_per_million",
        "eval_price_fast_input_per_million",
        "eval_price_fast_output_per_million",
        "eval_price_answer_input_per_million",
        "eval_price_answer_output_per_million",
        "eval_price_judge_input_per_million",
        "eval_price_judge_output_per_million",
        mode="before",
    )
    @classmethod
    def empty_price_to_none(cls, value: object) -> object:
        if value is None:
            return None
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator(
        "openai_api_key",
        "embedding_model",
        "llm_fast_model",
        "llm_answer_model",
        "llm_judge_model",
    )
    @classmethod
    def normalize_optional_secret(cls, value: str) -> str:
        return value.strip()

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
