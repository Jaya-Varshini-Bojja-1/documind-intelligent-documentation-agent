from __future__ import annotations

import uuid
from collections.abc import Iterator
from urllib.parse import urlparse, urlunparse

import psycopg
import pytest
from app.config import get_settings
from app.migrate import apply_migrations
from psycopg import sql


def postgres_available() -> bool:
    settings = get_settings()
    try:
        with psycopg.connect(settings.database_url, connect_timeout=3) as connection:
            connection.execute("SELECT 1")
        return True
    except Exception:
        return False


def database_url_for(db_name: str) -> str:
    parsed = urlparse(get_settings().database_url)
    return urlunparse(parsed._replace(path=f"/{db_name}"))


def cleanup_test_rows(connection: psycopg.Connection) -> None:
    """Delete test rows. Refuses to run against a database not named for tests."""
    (database,) = connection.execute("SELECT current_database()").fetchone()
    if "test" not in database:
        raise RuntimeError(
            f"Refusing to delete rows from non-test database {database!r}. "
            "Run the tests with DATABASE_URL pointing at a database whose name "
            "contains 'test'."
        )
    connection.execute("DELETE FROM eval_run_judgements")
    connection.execute("DELETE FROM eval_run_metrics")
    connection.execute("DELETE FROM eval_run_items")
    connection.execute("DELETE FROM eval_runs")
    connection.execute("DELETE FROM eval_locator_resolutions")
    connection.execute("DELETE FROM documents")
    connection.execute("DELETE FROM collections WHERE is_default = false")
    connection.execute(
        "UPDATE collections SET name = 'Default' WHERE is_default = true"
    )


@pytest.fixture(scope="session")
def postgres_ready() -> None:
    if not postgres_available():
        pytest.skip("Compose Postgres is not available")
    apply_migrations()


@pytest.fixture
def db_conn(postgres_ready: None) -> Iterator[psycopg.Connection]:
    connection = psycopg.connect(get_settings().database_url, autocommit=True)
    try:
        yield connection
    finally:
        try:
            cleanup_test_rows(connection)
        finally:
            connection.close()


@pytest.fixture
def unique_slug() -> str:
    return f"test-{uuid.uuid4().hex}"


@pytest.fixture
def temp_database(postgres_ready: None) -> Iterator[str]:
    db_name = f"m1_{uuid.uuid4().hex}"
    admin = psycopg.connect(get_settings().database_url, autocommit=True)
    try:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(db_name)))
        yield database_url_for(db_name)
    finally:
        admin.execute(
            sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(
                sql.Identifier(db_name)
            )
        )
        admin.close()
