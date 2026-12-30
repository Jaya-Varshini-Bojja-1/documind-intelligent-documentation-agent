from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import TypedDict

import psycopg
from psycopg_pool import ConnectionPool

from app.config import get_settings

_pool: ConnectionPool | None = None


class ReadyStatus(TypedDict):
    ready: bool
    postgres: str
    pgvector: str
    schema: str


def open_pool() -> ConnectionPool:
    """Open the process-level synchronous connection pool."""
    global _pool
    if _pool is None:
        settings = get_settings()
        _pool = ConnectionPool(
            conninfo=settings.database_url,
            min_size=settings.db_pool_min_size,
            max_size=settings.db_pool_max_size,
            open=False,
        )
        _pool.open(wait=False)
    return _pool


def close_pool() -> None:
    """Close the process-level connection pool if it is open."""
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None


def get_pool() -> ConnectionPool:
    if _pool is None:
        return open_pool()
    return _pool


@contextmanager
def pooled_connection() -> Iterator[psycopg.Connection]:
    with get_pool().connection() as connection:
        yield connection


@contextmanager
def transaction(
    connection: psycopg.Connection | None = None,
) -> Iterator[psycopg.Connection]:
    """Yield a connection inside a transaction.

    If the caller passes an existing connection, that connection owns the
    transaction boundary and this helper does not nest another transaction.
    """
    if connection is not None:
        yield connection
        return

    with pooled_connection() as pooled, pooled.transaction():
        yield pooled


def check_database_ready() -> ReadyStatus:
    """Return Postgres, pgvector, and schema readiness without credentials."""
    settings = get_settings()
    unavailable: ReadyStatus = {
        "ready": False,
        "postgres": "unavailable",
        "pgvector": "unavailable",
        "schema": "unavailable",
    }
    try:
        with psycopg.connect(settings.database_url, connect_timeout=3) as connection:
            with connection.cursor() as cursor:
                cursor.execute("SELECT 1")
                cursor.execute(
                    "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
                )
                extension = cursor.fetchone()
                cursor.execute(
                    """
                    SELECT 1
                    FROM information_schema.tables
                    WHERE table_schema = 'public'
                      AND table_name = 'schema_migrations'
                    """
                )
                migrations_table = cursor.fetchone()
                schema_applied = None
                if migrations_table is not None:
                    cursor.execute(
                        """
                        SELECT COUNT(*) = 5
                        FROM schema_migrations
                        WHERE version IN ('001', '002', '003', '004', '005')
                        """
                    )
                    schema_applied = cursor.fetchone()
    except Exception:
        return unavailable

    postgres = "ok"
    pgvector = "ok" if extension is not None else "unavailable"
    schema = "ok" if schema_applied is not None and schema_applied[0] else "unavailable"
    return {
        "ready": pgvector == "ok" and schema == "ok",
        "postgres": postgres,
        "pgvector": pgvector,
        "schema": schema,
    }


@contextmanager
def read_connection(
    connection: psycopg.Connection | None,
) -> Iterator[psycopg.Connection]:
    """Use the caller's connection, or borrow one from the pool."""
    if connection is not None:
        yield connection
        return
    with pooled_connection() as owned:
        yield owned


def vector_literal(values: Sequence[float]) -> str:
    """Format an embedding as a pgvector text literal."""
    return "[" + ",".join(str(value) for value in values) + "]"
