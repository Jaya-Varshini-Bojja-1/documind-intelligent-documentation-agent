from pathlib import Path

import pytest
from app.migrate import (
    MigrationError,
    checksum_file,
    discover_migrations,
)


def _write(path: Path, name: str, content: str = "SELECT 1;\n") -> Path:
    file_path = path / name
    file_path.write_text(content, encoding="utf-8")
    return file_path


def test_discover_migrations_orders_by_filename(tmp_path: Path) -> None:
    _write(tmp_path, "002_second.sql")
    _write(tmp_path, "001_first.sql")
    discovered = discover_migrations(tmp_path)
    assert [item.filename for item in discovered] == [
        "001_first.sql",
        "002_second.sql",
    ]
    assert [item.version for item in discovered] == ["001", "002"]


def test_discover_migrations_rejects_invalid_filename(tmp_path: Path) -> None:
    _write(tmp_path, "001_ok.sql")
    _write(tmp_path, "Bad.sql")
    with pytest.raises(MigrationError, match="Invalid migration filename"):
        discover_migrations(tmp_path)


def test_discover_migrations_rejects_duplicate_versions(tmp_path: Path) -> None:
    _write(tmp_path, "001_first.sql")
    _write(tmp_path, "001_other.sql")
    with pytest.raises(MigrationError, match="Duplicate migration version"):
        discover_migrations(tmp_path)


def test_checksum_file_changes_when_contents_change(tmp_path: Path) -> None:
    path = _write(tmp_path, "001_first.sql", "SELECT 1;\n")
    original = checksum_file(path)
    path.write_text("SELECT 2;\n", encoding="utf-8")
    assert checksum_file(path) != original


def test_discover_migrations_ignores_non_sql_files(tmp_path: Path) -> None:
    _write(tmp_path, "001_first.sql")
    (tmp_path / "README.txt").write_text("ignore me\n", encoding="utf-8")
    discovered = discover_migrations(tmp_path)
    assert [item.filename for item in discovered] == ["001_first.sql"]
