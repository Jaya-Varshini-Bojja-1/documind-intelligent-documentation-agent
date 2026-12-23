from typing import TypedDict

import psycopg

from app.config import get_settings


class ReadyStatus(TypedDict):
    ready: bool
    postgres: str
    pgvector: str


def check_database_ready() -> ReadyStatus:
    """Return Postgres and pgvector readiness without exposing credentials."""
    settings = get_settings()
    try:
        with psycopg.connect(settings.database_url, connect_timeout=3) as connection:
            with connection.cursor() as cursor:
                cursor.execute("SELECT 1")
                cursor.execute(
                    "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
                )
                extension = cursor.fetchone()
    except Exception:
        return {
            "ready": False,
            "postgres": "unavailable",
            "pgvector": "unavailable",
        }

    if extension is None:
        return {
            "ready": False,
            "postgres": "ok",
            "pgvector": "unavailable",
        }

    return {
        "ready": True,
        "postgres": "ok",
        "pgvector": "ok",
    }
