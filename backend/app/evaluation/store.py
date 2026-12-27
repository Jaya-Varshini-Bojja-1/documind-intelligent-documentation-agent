"""PostgreSQL persistence for evaluation runs."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from uuid import UUID

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Json

from app.db import pooled_connection
from app.evaluation.errors import EvaluationError


def create_run(
    *,
    split: str,
    held_out: bool,
    collection_id: UUID | None,
    snapshot: dict[str, Any],
    connection: psycopg.Connection | None = None,
) -> UUID:
    sql = """
        INSERT INTO eval_runs (split, held_out, status, collection_id, snapshot)
        VALUES (%s, %s, 'running', %s, %s)
        RETURNING id
    """
    row = _execute_returning(
        sql,
        (split, held_out, collection_id, Json(snapshot)),
        connection=connection,
    )
    return row["id"]


def finish_run(
    run_id: UUID,
    *,
    status: str,
    summary: dict[str, Any],
    connection: psycopg.Connection | None = None,
) -> None:
    _execute(
        """
        UPDATE eval_runs
        SET status = %s, summary = %s, completed_at = now()
        WHERE id = %s
        """,
        (status, Json(summary), run_id),
        connection=connection,
    )


def insert_item(
    run_id: UUID,
    *,
    question_id: str,
    variant: str,
    status: str,
    result: dict[str, Any],
    connection: psycopg.Connection | None = None,
) -> None:
    _execute(
        """
        INSERT INTO eval_run_items (run_id, question_id, variant, status, result)
        VALUES (%s, %s, %s, %s, %s)
        """,
        (run_id, question_id, variant, status, Json(result)),
        connection=connection,
    )


def insert_metrics(
    run_id: UUID,
    *,
    variant: str,
    scope: str,
    metrics: dict[str, Any],
    question_id: str | None = None,
    connection: psycopg.Connection | None = None,
) -> None:
    _execute(
        """
        INSERT INTO eval_run_metrics (run_id, question_id, variant, scope, metrics)
        VALUES (%s, %s, %s, %s, %s)
        """,
        (run_id, question_id, variant, scope, Json(metrics)),
        connection=connection,
    )


def insert_judgement(
    run_id: UUID,
    *,
    question_id: str,
    variant: str,
    kind: str,
    payload: dict[str, Any],
    connection: psycopg.Connection | None = None,
) -> None:
    _execute(
        """
        INSERT INTO eval_run_judgements (run_id, question_id, variant, kind, payload)
        VALUES (%s, %s, %s, %s, %s)
        """,
        (run_id, question_id, variant, kind, Json(payload)),
        connection=connection,
    )


def replace_locator_resolutions(
    collection_id: UUID,
    *,
    corpus_sha256: str,
    dataset_sha256: str,
    rows: Sequence[dict[str, Any]],
    connection: psycopg.Connection | None = None,
) -> None:
    if connection is not None:
        with connection.transaction():
            _replace_locator_rows(
                collection_id,
                corpus_sha256=corpus_sha256,
                dataset_sha256=dataset_sha256,
                rows=rows,
                connection=connection,
            )
        return
    with pooled_connection() as owned:
        with owned.transaction():
            _replace_locator_rows(
                collection_id,
                corpus_sha256=corpus_sha256,
                dataset_sha256=dataset_sha256,
                rows=rows,
                connection=owned,
            )


def _replace_locator_rows(
    collection_id: UUID,
    *,
    corpus_sha256: str,
    dataset_sha256: str,
    rows: Sequence[dict[str, Any]],
    connection: psycopg.Connection,
) -> None:
    connection.execute(
        """
        DELETE FROM eval_locator_resolutions
        WHERE collection_id = %s
        """,
        (collection_id,),
    )
    for row in rows:
        connection.execute(
            """
            INSERT INTO eval_locator_resolutions (
                collection_id, corpus_sha256, dataset_sha256,
                question_id, locator, chunk_id, match_count
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            """,
            (
                collection_id,
                corpus_sha256,
                dataset_sha256,
                row["question_id"],
                Json(row["locator"]),
                row["chunk_id"],
                row["match_count"],
            ),
        )


def get_run(
    run_id: UUID, connection: psycopg.Connection | None = None
) -> dict[str, Any]:
    row = _fetch_one(
        "SELECT * FROM eval_runs WHERE id = %s",
        (run_id,),
        connection=connection,
    )
    if row is None:
        raise EvaluationError("Evaluation run not found")
    return row


def list_run_items(
    run_id: UUID, connection: psycopg.Connection | None = None
) -> list[dict[str, Any]]:
    return _fetch_all(
        """
        SELECT * FROM eval_run_items
        WHERE run_id = %s
        ORDER BY variant, question_id
        """,
        (run_id,),
        connection=connection,
    )


def list_run_metrics(
    run_id: UUID, connection: psycopg.Connection | None = None
) -> list[dict[str, Any]]:
    return _fetch_all(
        """
        SELECT * FROM eval_run_metrics
        WHERE run_id = %s
        ORDER BY variant, scope, question_id
        """,
        (run_id,),
        connection=connection,
    )


def list_locator_resolutions(
    collection_id: UUID,
    connection: psycopg.Connection | None = None,
) -> list[dict[str, Any]]:
    return _fetch_all(
        """
        SELECT question_id, locator, chunk_id, match_count
        FROM eval_locator_resolutions
        WHERE collection_id = %s
        """,
        (collection_id,),
        connection=connection,
    )


def _execute(
    sql: str,
    params: tuple[object, ...],
    connection: psycopg.Connection | None,
) -> None:
    if connection is not None:
        connection.execute(sql, params)
        return
    with pooled_connection() as owned:
        owned.execute(sql, params)


def _execute_returning(
    sql: str,
    params: tuple[object, ...],
    connection: psycopg.Connection | None,
) -> dict[str, Any]:
    if connection is not None:
        with connection.cursor(row_factory=dict_row) as cursor:
            cursor.execute(sql, params)
            row = cursor.fetchone()
    else:
        with pooled_connection() as owned:
            with owned.cursor(row_factory=dict_row) as cursor:
                cursor.execute(sql, params)
                row = cursor.fetchone()
    if row is None:
        raise EvaluationError("Evaluation write did not return a row")
    return row


def _fetch_one(
    sql: str,
    params: tuple[object, ...],
    connection: psycopg.Connection | None,
) -> dict[str, Any] | None:
    rows = _fetch_all(sql, params, connection)
    return rows[0] if rows else None


def _fetch_all(
    sql: str,
    params: tuple[object, ...],
    connection: psycopg.Connection | None,
) -> list[dict[str, Any]]:
    if connection is not None:
        with connection.cursor(row_factory=dict_row) as cursor:
            cursor.execute(sql, params)
            return list(cursor.fetchall())
    with pooled_connection() as owned:
        with owned.cursor(row_factory=dict_row) as cursor:
            cursor.execute(sql, params)
            return list(cursor.fetchall())
