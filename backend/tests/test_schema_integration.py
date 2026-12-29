from __future__ import annotations

import shutil
import threading
import time
from pathlib import Path

import psycopg
import pytest
from app.db import check_database_ready
from app.migrate import (
    ADVISORY_LOCK_KEY,
    DEFAULT_SQL_DIR,
    MigrationError,
    apply_migrations,
    checksum_file,
)
from psycopg.errors import (
    CheckViolation,
    DataException,
    ForeignKeyViolation,
    RaiseException,
    UniqueViolation,
)

pytestmark = pytest.mark.integration

VECTOR_384 = "[" + ",".join(["0"] * 384) + "]"
VECTOR_2 = "[0,1]"


def _table_exists(connection: psycopg.Connection, name: str) -> bool:
    row = connection.execute(
        """
        SELECT 1
        FROM information_schema.tables
        WHERE table_schema = 'public' AND table_name = %s
        """,
        (name,),
    ).fetchone()
    return row is not None


def test_migrator_creates_schema_and_is_repeatable(temp_database: str) -> None:
    apply_migrations(database_url=temp_database)
    with psycopg.connect(temp_database, autocommit=True) as connection:
        assert _table_exists(connection, "schema_migrations")
        assert _table_exists(connection, "collections")
        assert _table_exists(connection, "documents")
        assert _table_exists(connection, "chunks")
        row = connection.execute(
            """
            SELECT version, filename
            FROM schema_migrations
            WHERE version = '001'
            """
        ).fetchone()
        assert row == ("001", "001_persistence_foundation.sql")
        row_002 = connection.execute(
            """
            SELECT version, filename
            FROM schema_migrations
            WHERE version = '002'
            """
        ).fetchone()
        assert row_002 == ("002", "002_ingestion_metadata.sql")
        row_003 = connection.execute(
            """
            SELECT version, filename
            FROM schema_migrations
            WHERE version = '003'
            """
        ).fetchone()
        assert row_003 == ("003", "003_hybrid_retrieval.sql")
        default_row = connection.execute(
            "SELECT slug, name, is_default FROM collections WHERE is_default = true"
        ).fetchone()
        assert default_row == ("default", "Default", True)

    apply_migrations(database_url=temp_database)
    with psycopg.connect(temp_database, autocommit=True) as connection:
        count = connection.execute("SELECT count(*) FROM schema_migrations").fetchone()
        assert count == (5,)
        versions = [
            row[0]
            for row in connection.execute(
                "SELECT version FROM schema_migrations ORDER BY version"
            ).fetchall()
        ]
        assert versions == ["001", "002", "003", "004", "005"]
        row_004 = connection.execute(
            """
            SELECT version, filename
            FROM schema_migrations
            WHERE version = '004'
            """
        ).fetchone()
        assert row_004 == ("004", "004_evaluation.sql")


def test_failed_migration_rolls_back_and_releases_lock(
    temp_database: str, tmp_path: Path
) -> None:
    sql_dir = tmp_path / "sql"
    shutil.copytree(DEFAULT_SQL_DIR, sql_dir)
    apply_migrations(sql_dir=sql_dir, database_url=temp_database)

    (sql_dir / "006_broken.sql").write_text(
        "SELECT 1 FROM missing_table;\n", encoding="utf-8"
    )
    with pytest.raises(MigrationError, match="Failed to apply migration"):
        apply_migrations(sql_dir=sql_dir, database_url=temp_database)

    with psycopg.connect(temp_database, autocommit=True) as connection:
        versions = [
            row[0]
            for row in connection.execute(
                "SELECT version FROM schema_migrations ORDER BY version"
            ).fetchall()
        ]
        assert versions == ["001", "002", "003", "004", "005"]
        locked = connection.execute(
            "SELECT pg_try_advisory_lock(%s)", (ADVISORY_LOCK_KEY,)
        ).fetchone()
        assert locked == (True,)
        connection.execute("SELECT pg_advisory_unlock(%s)", (ADVISORY_LOCK_KEY,))

    (sql_dir / "006_broken.sql").write_text("SELECT 1;\n", encoding="utf-8")
    apply_migrations(sql_dir=sql_dir, database_url=temp_database)
    with psycopg.connect(temp_database, autocommit=True) as connection:
        versions = [
            row[0]
            for row in connection.execute(
                "SELECT version FROM schema_migrations ORDER BY version"
            ).fetchall()
        ]
        assert versions == ["001", "002", "003", "004", "005", "006"]


def test_failed_first_migration_leaves_no_application_schema(
    temp_database: str, tmp_path: Path
) -> None:
    sql_dir = tmp_path / "sql"
    sql_dir.mkdir()
    (sql_dir / "001_persistence_foundation.sql").write_text(
        "CREATE TABLE collections (id uuid);\nSELECT 1 FROM missing_table;\n",
        encoding="utf-8",
    )
    with pytest.raises(MigrationError, match="Failed to apply migration"):
        apply_migrations(sql_dir=sql_dir, database_url=temp_database)

    with psycopg.connect(temp_database, autocommit=True) as connection:
        assert _table_exists(connection, "schema_migrations")
        assert not _table_exists(connection, "collections")
        row = connection.execute("SELECT count(*) FROM schema_migrations").fetchone()
        assert row == (0,)
        locked = connection.execute(
            "SELECT pg_try_advisory_lock(%s)", (ADVISORY_LOCK_KEY,)
        ).fetchone()
        assert locked == (True,)
        connection.execute("SELECT pg_advisory_unlock(%s)", (ADVISORY_LOCK_KEY,))


def test_checksum_mismatch_fails_closed(temp_database: str, tmp_path: Path) -> None:
    sql_dir = tmp_path / "sql"
    shutil.copytree(DEFAULT_SQL_DIR, sql_dir)
    apply_migrations(sql_dir=sql_dir, database_url=temp_database)

    with psycopg.connect(temp_database, autocommit=True) as connection:
        original = connection.execute(
            "SELECT checksum_sha256 FROM schema_migrations WHERE version = '001'"
        ).fetchone()

    target = sql_dir / "001_persistence_foundation.sql"
    target.write_text(
        target.read_text(encoding="utf-8") + "\n-- mutated\n", encoding="utf-8"
    )
    (sql_dir / "006_later.sql").write_text("SELECT 1;\n", encoding="utf-8")

    with pytest.raises(MigrationError, match="Checksum mismatch"):
        apply_migrations(sql_dir=sql_dir, database_url=temp_database)

    with psycopg.connect(temp_database, autocommit=True) as connection:
        current = connection.execute(
            "SELECT checksum_sha256 FROM schema_migrations WHERE version = '001'"
        ).fetchone()
        versions = [
            row[0]
            for row in connection.execute(
                "SELECT version FROM schema_migrations ORDER BY version"
            ).fetchall()
        ]
        assert current == original
        assert versions == ["001", "002", "003", "004", "005"]


def test_recorded_filename_version_mismatch_fails_closed(temp_database: str) -> None:
    apply_migrations(database_url=temp_database)
    with psycopg.connect(temp_database, autocommit=True) as connection:
        connection.execute(
            """
            UPDATE schema_migrations
            SET filename = '001_other_name.sql'
            WHERE version = '001'
            """
        )
    with pytest.raises(MigrationError, match="filename/version mapping"):
        apply_migrations(database_url=temp_database)


def test_invalid_sql_filename_is_not_skipped(
    temp_database: str, tmp_path: Path
) -> None:
    sql_dir = tmp_path / "sql"
    shutil.copytree(DEFAULT_SQL_DIR, sql_dir)
    (sql_dir / "002_OK.sql").write_text("SELECT 1;\n", encoding="utf-8")
    with pytest.raises(MigrationError, match="Invalid migration filename"):
        apply_migrations(sql_dir=sql_dir, database_url=temp_database)
    with psycopg.connect(temp_database, autocommit=True) as connection:
        assert not _table_exists(connection, "collections")


def test_advisory_lock_serializes_migrators(temp_database: str) -> None:
    holder = psycopg.connect(temp_database)
    holder.execute("SELECT pg_advisory_lock(%s)", (ADVISORY_LOCK_KEY,))
    holder.commit()
    finished = threading.Event()
    errors: list[BaseException] = []

    def run_migrate() -> None:
        try:
            apply_migrations(database_url=temp_database)
        except BaseException as exc:
            errors.append(exc)
        finally:
            finished.set()

    worker = threading.Thread(target=run_migrate)
    worker.start()
    time.sleep(0.4)
    assert not finished.is_set()
    holder.execute("SELECT pg_advisory_unlock(%s)", (ADVISORY_LOCK_KEY,))
    holder.commit()
    holder.close()
    assert finished.wait(timeout=5)
    worker.join(timeout=5)
    assert errors == []


def test_schema_objects_and_vector_dimension(db_conn: psycopg.Connection) -> None:
    byte_size = db_conn.execute(
        """
        SELECT data_type
        FROM information_schema.columns
        WHERE table_name = 'documents' AND column_name = 'byte_size'
        """
    ).fetchone()
    assert byte_size == ("bigint",)

    indexes = {
        row[0]
        for row in db_conn.execute(
            """
            SELECT indexname
            FROM pg_indexes
            WHERE tablename IN ('documents', 'chunks', 'collections')
            """
        ).fetchall()
    }
    assert "chunks_document_id_idx" not in indexes
    assert "chunks_collection_id_idx" in indexes
    assert "documents_collection_id_idx" in indexes

    unique_doc_ordinal = db_conn.execute(
        """
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'chunks_document_id_ordinal_key'
        """
    ).fetchone()
    assert unique_doc_ordinal == (1,)

    default_id = db_conn.execute(
        "SELECT id FROM collections WHERE is_default = true"
    ).fetchone()[0]
    document_id = db_conn.execute(
        """
        INSERT INTO documents (collection_id, filename, status)
        VALUES (%s, 'vector.txt', 'ready')
        RETURNING id
        """,
        (default_id,),
    ).fetchone()[0]
    db_conn.execute(
        """
        INSERT INTO chunks (collection_id, document_id, ordinal, content, embedding)
        VALUES (%s, %s, 0, 'ok', %s::vector)
        """,
        (default_id, document_id, VECTOR_384),
    )
    with pytest.raises(DataException, match="expected 384 dimensions, not 2"):
        db_conn.execute(
            """
            INSERT INTO chunks (collection_id, document_id, ordinal, content, embedding)
            VALUES (%s, %s, 1, 'bad', %s::vector)
            """,
            (default_id, document_id, VECTOR_2),
        )


def test_constraints_and_default_collection_protection(
    db_conn: psycopg.Connection, unique_slug: str
) -> None:
    default_id = db_conn.execute(
        "SELECT id FROM collections WHERE is_default = true"
    ).fetchone()[0]

    with pytest.raises(ForeignKeyViolation):
        db_conn.execute(
            """
            INSERT INTO documents (collection_id, filename, status)
            VALUES ('00000000-0000-0000-0000-000000000001', 'missing.txt', 'pending')
            """
        )

    other_id = db_conn.execute(
        """
        INSERT INTO collections (slug, name, is_default)
        VALUES (%s, 'Other', false)
        RETURNING id
        """,
        (unique_slug,),
    ).fetchone()[0]
    document_id = db_conn.execute(
        """
        INSERT INTO documents (collection_id, filename, status)
        VALUES (%s, 'doc.txt', 'ready')
        RETURNING id
        """,
        (default_id,),
    ).fetchone()[0]
    db_conn.execute(
        """
        INSERT INTO chunks (collection_id, document_id, ordinal, content)
        VALUES (%s, %s, 0, 'chunk')
        """,
        (default_id, document_id),
    )
    with pytest.raises(ForeignKeyViolation):
        db_conn.execute(
            """
            INSERT INTO chunks (collection_id, document_id, ordinal, content)
            VALUES (%s, %s, 1, 'cross')
            """,
            (other_id, document_id),
        )
    with pytest.raises(UniqueViolation):
        db_conn.execute(
            """
            INSERT INTO chunks (collection_id, document_id, ordinal, content)
            VALUES (%s, %s, 0, 'dup')
            """,
            (default_id, document_id),
        )
    with pytest.raises(UniqueViolation):
        db_conn.execute(
            "INSERT INTO collections (slug, name) VALUES ('default', 'Again')"
        )
    with pytest.raises(UniqueViolation):
        db_conn.execute(
            """
            INSERT INTO collections (slug, name, is_default)
            VALUES (%s, 'Second default', true)
            """,
            (f"{unique_slug}-default",),
        )
    with pytest.raises(CheckViolation):
        db_conn.execute(
            """
            INSERT INTO documents (collection_id, filename, status)
            VALUES (%s, 'bad.txt', 'uploaded')
            """,
            (default_id,),
        )
    with pytest.raises(RaiseException, match="default collection cannot be deleted"):
        db_conn.execute("DELETE FROM collections WHERE id = %s", (default_id,))
    with pytest.raises(
        RaiseException, match="default collection designation cannot be removed"
    ):
        db_conn.execute(
            "UPDATE collections SET is_default = false WHERE id = %s",
            (default_id,),
        )
    with pytest.raises(
        RaiseException, match="default collection slug cannot be changed"
    ):
        db_conn.execute(
            "UPDATE collections SET slug = 'renamed' WHERE id = %s",
            (default_id,),
        )

    before = db_conn.execute(
        "SELECT created_at, updated_at FROM collections WHERE id = %s",
        (default_id,),
    ).fetchone()
    time.sleep(0.01)
    db_conn.execute(
        "UPDATE collections SET name = 'Renamed Default' WHERE id = %s",
        (default_id,),
    )
    after = db_conn.execute(
        "SELECT name, created_at, updated_at FROM collections WHERE id = %s",
        (default_id,),
    ).fetchone()
    assert after[0] == "Renamed Default"
    assert after[1] == before[0]
    assert after[2] > before[1]


def test_updated_at_triggers_for_documents_and_chunks(
    db_conn: psycopg.Connection,
) -> None:
    default_id = db_conn.execute(
        "SELECT id FROM collections WHERE is_default = true"
    ).fetchone()[0]
    document = db_conn.execute(
        """
        INSERT INTO documents (collection_id, filename, status)
        VALUES (%s, 'stamp.txt', 'pending')
        RETURNING id, created_at, updated_at
        """,
        (default_id,),
    ).fetchone()
    chunk = db_conn.execute(
        """
        INSERT INTO chunks (collection_id, document_id, ordinal, content)
        VALUES (%s, %s, 0, 'before')
        RETURNING id, created_at, updated_at
        """,
        (default_id, document[0]),
    ).fetchone()
    time.sleep(0.01)
    db_conn.execute(
        "UPDATE documents SET status = 'ready' WHERE id = %s",
        (document[0],),
    )
    db_conn.execute(
        "UPDATE chunks SET content = 'after' WHERE id = %s",
        (chunk[0],),
    )
    document_after = db_conn.execute(
        "SELECT created_at, updated_at FROM documents WHERE id = %s",
        (document[0],),
    ).fetchone()
    chunk_after = db_conn.execute(
        "SELECT created_at, updated_at FROM chunks WHERE id = %s",
        (chunk[0],),
    ).fetchone()
    assert document_after[0] == document[1]
    assert document_after[1] > document[2]
    assert chunk_after[0] == chunk[1]
    assert chunk_after[1] > chunk[2]


def test_ready_requires_schema(
    temp_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    with psycopg.connect(temp_database, autocommit=True) as connection:
        connection.execute("CREATE EXTENSION IF NOT EXISTS vector")

    class _Settings:
        database_url = temp_database

    monkeypatch.setattr("app.db.get_settings", lambda: _Settings())
    status = check_database_ready()
    assert status["postgres"] == "ok"
    assert status["pgvector"] == "ok"
    assert status["schema"] == "unavailable"
    assert status["ready"] is False

    apply_migrations(database_url=temp_database)
    status = check_database_ready()
    assert status == {
        "ready": True,
        "postgres": "ok",
        "pgvector": "ok",
        "schema": "ok",
    }


def test_migration_001_remains_unchanged(temp_database: str) -> None:
    apply_migrations(database_url=temp_database)
    recorded = None
    with psycopg.connect(temp_database, autocommit=True) as connection:
        recorded = connection.execute(
            """
            SELECT filename, checksum_sha256
            FROM schema_migrations
            WHERE version = '001'
            """
        ).fetchone()
    assert recorded == (
        "001_persistence_foundation.sql",
        checksum_file(DEFAULT_SQL_DIR / "001_persistence_foundation.sql"),
    )


def test_migration_002_columns_and_checksum_index(
    db_conn: psycopg.Connection, unique_slug: str
) -> None:
    document_columns = {
        row[0]: row[1]
        for row in db_conn.execute(
            """
            SELECT column_name, data_type
            FROM information_schema.columns
            WHERE table_name = 'documents'
              AND column_name IN ('extracted_text', 'ingestion_heartbeat_at')
            """
        ).fetchall()
    }
    assert document_columns == {
        "extracted_text": "text",
        "ingestion_heartbeat_at": "timestamp with time zone",
    }

    chunk_columns = {
        row[0]: row[1]
        for row in db_conn.execute(
            """
            SELECT column_name, data_type
            FROM information_schema.columns
            WHERE table_name = 'chunks'
              AND column_name IN (
                  'heading_path',
                  'page_number',
                  'section_kind',
                  'openapi_method',
                  'openapi_path',
                  'openapi_operation_id'
              )
            """
        ).fetchall()
    }
    assert chunk_columns == {
        "heading_path": "text",
        "page_number": "integer",
        "section_kind": "text",
        "openapi_method": "text",
        "openapi_path": "text",
        "openapi_operation_id": "text",
    }

    index_def = db_conn.execute(
        """
        SELECT indexdef
        FROM pg_indexes
        WHERE indexname = 'documents_collection_checksum_uidx'
        """
    ).fetchone()
    assert index_def is not None
    definition = index_def[0]
    assert "UNIQUE INDEX" in definition
    assert "collection_id" in definition
    assert "checksum_sha256" in definition
    assert "pending" in definition
    assert "ready" in definition

    default_id = db_conn.execute(
        "SELECT id FROM collections WHERE is_default = true"
    ).fetchone()[0]
    other_id = db_conn.execute(
        """
        INSERT INTO collections (slug, name, is_default)
        VALUES (%s, 'Checksum Isolation', false)
        RETURNING id
        """,
        (unique_slug,),
    ).fetchone()[0]

    db_conn.execute(
        """
        INSERT INTO documents (
            collection_id, filename, checksum_sha256, status
        )
        VALUES (%s, 'one.txt', 'abc123', 'pending')
        """,
        (default_id,),
    )
    with pytest.raises(UniqueViolation):
        db_conn.execute(
            """
            INSERT INTO documents (
                collection_id, filename, checksum_sha256, status
            )
            VALUES (%s, 'two.txt', 'abc123', 'ready')
            """,
            (default_id,),
        )

    db_conn.execute(
        """
        INSERT INTO documents (
            collection_id, filename, checksum_sha256, status
        )
        VALUES (%s, 'failed.txt', 'abc123', 'failed')
        """,
        (default_id,),
    )
    db_conn.execute(
        """
        INSERT INTO documents (
            collection_id, filename, checksum_sha256, status
        )
        VALUES (%s, 'other.txt', 'abc123', 'ready')
        """,
        (other_id,),
    )
    db_conn.execute(
        """
        INSERT INTO documents (collection_id, filename, status)
        VALUES (%s, 'null-a.txt', 'ready'), (%s, 'null-b.txt', 'ready')
        """,
        (default_id, default_id),
    )

    document_id = db_conn.execute(
        """
        INSERT INTO documents (collection_id, filename, status)
        VALUES (%s, 'meta.txt', 'ready')
        RETURNING id
        """,
        (default_id,),
    ).fetchone()[0]
    with pytest.raises(CheckViolation):
        db_conn.execute(
            """
            INSERT INTO chunks (
                collection_id, document_id, ordinal, content, page_number
            )
            VALUES (%s, %s, 0, 'bad-page', 0)
            """,
            (default_id, document_id),
        )
    with pytest.raises(CheckViolation):
        db_conn.execute(
            """
            INSERT INTO chunks (
                collection_id, document_id, ordinal, content, section_kind
            )
            VALUES (%s, %s, 1, 'bad-kind', 'unknown')
            """,
            (default_id, document_id),
        )


def test_ready_requires_migration_002(
    temp_database: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sql_dir = tmp_path / "sql"
    sql_dir.mkdir()
    shutil.copy(
        DEFAULT_SQL_DIR / "001_persistence_foundation.sql",
        sql_dir / "001_persistence_foundation.sql",
    )
    apply_migrations(sql_dir=sql_dir, database_url=temp_database)

    class _Settings:
        database_url = temp_database

    monkeypatch.setattr("app.db.get_settings", lambda: _Settings())
    status = check_database_ready()
    assert status["postgres"] == "ok"
    assert status["pgvector"] == "ok"
    assert status["schema"] == "unavailable"
    assert status["ready"] is False

    apply_migrations(database_url=temp_database)
    status = check_database_ready()
    assert status == {
        "ready": True,
        "postgres": "ok",
        "pgvector": "ok",
        "schema": "ok",
    }


def test_migration_003_search_vector_and_gin_index(
    db_conn: psycopg.Connection,
) -> None:
    column = db_conn.execute(
        """
        SELECT data_type, is_generated, generation_expression
        FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = 'chunks'
          AND column_name = 'search_vector'
        """
    ).fetchone()
    assert column is not None
    data_type, is_generated, generation_expression = column
    assert data_type == "tsvector"
    assert is_generated == "ALWAYS"
    assert "to_tsvector" in generation_expression
    assert "simple" in generation_expression
    assert "content" in generation_expression

    generated = db_conn.execute(
        """
        SELECT attgenerated
        FROM pg_attribute
        WHERE attrelid = 'chunks'::regclass
          AND attname = 'search_vector'
          AND NOT attisdropped
        """
    ).fetchone()
    assert generated == ("s",)

    index_def = db_conn.execute(
        """
        SELECT indexdef
        FROM pg_indexes
        WHERE indexname = 'chunks_search_vector_gin_idx'
        """
    ).fetchone()
    assert index_def is not None
    definition = index_def[0]
    assert "using gin" in definition.lower()
    assert "search_vector" in definition

    index_names = {
        row[0]
        for row in db_conn.execute(
            """
            SELECT indexname
            FROM pg_indexes
            WHERE tablename = 'chunks'
            """
        ).fetchall()
    }
    assert "chunks_collection_id_idx" in index_names
    assert "chunks_search_vector_gin_idx" in index_names
    assert not any(
        "hnsw" in name or "ivfflat" in name or "trgm" in name for name in index_names
    )

    default_id = db_conn.execute(
        "SELECT id FROM collections WHERE is_default = true"
    ).fetchone()[0]
    document_id = db_conn.execute(
        """
        INSERT INTO documents (collection_id, filename, status)
        VALUES (%s, 'fts.txt', 'ready')
        RETURNING id
        """,
        (default_id,),
    ).fetchone()[0]
    search_vector = db_conn.execute(
        """
        INSERT INTO chunks (collection_id, document_id, ordinal, content)
        VALUES (%s, %s, 0, 'Auth tokens expire')
        RETURNING search_vector::text
        """,
        (default_id, document_id),
    ).fetchone()[0]
    assert "auth" in search_vector
    assert "tokens" in search_vector
    assert "expire" in search_vector


def test_ready_requires_migration_003(
    temp_database: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sql_dir = tmp_path / "sql"
    sql_dir.mkdir()
    shutil.copy(
        DEFAULT_SQL_DIR / "001_persistence_foundation.sql",
        sql_dir / "001_persistence_foundation.sql",
    )
    shutil.copy(
        DEFAULT_SQL_DIR / "002_ingestion_metadata.sql",
        sql_dir / "002_ingestion_metadata.sql",
    )
    apply_migrations(sql_dir=sql_dir, database_url=temp_database)

    class _Settings:
        database_url = temp_database

    monkeypatch.setattr("app.db.get_settings", lambda: _Settings())
    status = check_database_ready()
    assert status["postgres"] == "ok"
    assert status["pgvector"] == "ok"
    assert status["schema"] == "unavailable"
    assert status["ready"] is False

    apply_migrations(database_url=temp_database)
    status = check_database_ready()
    assert status == {
        "ready": True,
        "postgres": "ok",
        "pgvector": "ok",
        "schema": "ok",
    }
