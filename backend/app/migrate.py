"""Apply numbered SQL migrations with checksum and advisory-lock protection."""

from __future__ import annotations

import hashlib
import logging
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import psycopg
from psycopg import ClientCursor

from app.config import get_settings

logger = logging.getLogger(__name__)

ADVISORY_LOCK_KEY = 881001001
MIGRATION_FILENAME_RE = re.compile(r"^[0-9]{3}_[a-z0-9_]+\.sql$")
DEFAULT_SQL_DIR = Path(__file__).resolve().parents[1] / "sql"

SCHEMA_MIGRATIONS_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version text PRIMARY KEY,
    filename text NOT NULL,
    checksum_sha256 text NOT NULL,
    applied_at timestamptz NOT NULL DEFAULT now()
)
"""


class MigrationError(Exception):
    """Raised when migration discovery, validation, or application fails."""


@dataclass(frozen=True)
class MigrationFile:
    version: str
    filename: str
    path: Path
    checksum_sha256: str


def checksum_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def discover_migrations(sql_dir: Path) -> list[MigrationFile]:
    if not sql_dir.is_dir():
        raise MigrationError(f"Migration directory does not exist: {sql_dir}")

    sql_files = sorted(
        path for path in sql_dir.iterdir() if path.is_file() and path.suffix == ".sql"
    )
    migrations: list[MigrationFile] = []
    versions: dict[str, str] = {}

    for path in sql_files:
        filename = path.name
        if not MIGRATION_FILENAME_RE.fullmatch(filename):
            raise MigrationError(f"Invalid migration filename: {filename}")
        version = filename[:3]
        if version in versions:
            raise MigrationError(
                "Duplicate migration version "
                f"{version}: {versions[version]} and {filename}"
            )
        versions[version] = filename
        migrations.append(
            MigrationFile(
                version=version,
                filename=filename,
                path=path,
                checksum_sha256=checksum_file(path),
            )
        )
    return migrations


def _connection_usable(connection: psycopg.Connection) -> bool:
    return not connection.closed and not connection.broken


def _rollback_if_needed(connection: psycopg.Connection, transaction_open: bool) -> None:
    if transaction_open and _connection_usable(connection):
        connection.rollback()


def _release_lock_and_close(
    connection: psycopg.Connection | None, transaction_open: bool
) -> None:
    if connection is None:
        return
    try:
        if _connection_usable(connection):
            _rollback_if_needed(connection, transaction_open)
            connection.execute("SELECT pg_advisory_unlock(%s)", (ADVISORY_LOCK_KEY,))
            connection.commit()
    except Exception:
        logger.exception("Failed to release migration advisory lock")
    finally:
        try:
            connection.close()
        except Exception:
            logger.exception("Failed to close migration connection")


def _validate_applied_history(
    applied_rows: list[tuple[str, str, str]],
    discovered: dict[str, MigrationFile],
) -> None:
    for version, filename, checksum in applied_rows:
        expected_prefix = f"{version}_"
        if not MIGRATION_FILENAME_RE.fullmatch(filename):
            raise MigrationError(f"Recorded migration filename is invalid: {filename}")
        if not filename.startswith(expected_prefix):
            raise MigrationError(
                "Recorded migration filename/version mapping is inconsistent: "
                f"version {version} recorded as {filename}"
            )
        current = discovered.get(version)
        if current is None:
            raise MigrationError(f"Recorded migration file is missing: {filename}")
        if current.filename != filename:
            raise MigrationError(
                "Recorded migration filename/version mapping is inconsistent: "
                f"version {version} recorded as {filename}, found {current.filename}"
            )
        if current.checksum_sha256 != checksum:
            raise MigrationError(
                f"Checksum mismatch for already-applied migration {filename}"
            )


def apply_migrations(
    sql_dir: Path | None = None,
    database_url: str | None = None,
) -> None:
    """Apply pending SQL migrations using a dedicated locked connection."""
    directory = sql_dir or DEFAULT_SQL_DIR
    url = database_url or get_settings().database_url
    connection: psycopg.Connection | None = None
    transaction_open = False

    try:
        connection = psycopg.connect(url)
        connection.execute("SELECT pg_advisory_lock(%s)", (ADVISORY_LOCK_KEY,))
        connection.commit()

        connection.execute(SCHEMA_MIGRATIONS_SQL)
        connection.commit()

        discovered_list = discover_migrations(directory)
        discovered = {item.version: item for item in discovered_list}

        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT version, filename, checksum_sha256
                FROM schema_migrations
                ORDER BY version
                """
            )
            applied_rows = [
                (str(version), str(filename), str(checksum))
                for version, filename, checksum in cursor.fetchall()
            ]
        connection.commit()

        _validate_applied_history(applied_rows, discovered)
        applied_versions = {version for version, _, _ in applied_rows}

        for migration in discovered_list:
            if migration.version in applied_versions:
                continue
            sql_text = migration.path.read_text(encoding="utf-8")
            connection.execute("BEGIN")
            transaction_open = True
            try:
                with ClientCursor(connection) as cursor:
                    cursor.execute(sql_text)
                connection.execute(
                    """
                    INSERT INTO schema_migrations (
                        version, filename, checksum_sha256
                    )
                    VALUES (%s, %s, %s)
                    """,
                    (
                        migration.version,
                        migration.filename,
                        migration.checksum_sha256,
                    ),
                )
                connection.commit()
                transaction_open = False
            except Exception as exc:
                _rollback_if_needed(connection, transaction_open)
                transaction_open = False
                raise MigrationError(
                    f"Failed to apply migration {migration.filename}"
                ) from exc
    except MigrationError:
        raise
    except Exception as exc:
        if connection is not None:
            _rollback_if_needed(connection, transaction_open)
            transaction_open = False
        raise MigrationError("Migration failed") from exc
    finally:
        _release_lock_and_close(connection, transaction_open)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    try:
        apply_migrations()
    except MigrationError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
