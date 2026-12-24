from __future__ import annotations

import io
import os
from pathlib import Path
from uuid import uuid4

import pytest
from app.storage import (
    FileStorage,
    StorageConflictError,
    StorageError,
    StorageNotFoundError,
    StoragePathError,
    resolve_storage_root,
    sanitize_original_filename,
)


def test_store_and_read_round_trip(tmp_path: Path) -> None:
    storage = FileStorage(tmp_path / "uploads")
    collection_id = uuid4()
    document_id = uuid4()
    storage_path = storage.store(
        collection_id,
        document_id,
        "guide.md",
        b"# Title\n",
    )
    assert storage_path == f"{collection_id}/{document_id}/guide.md"
    resolved = storage.resolve(storage_path)
    assert resolved.is_relative_to(storage.root)
    assert storage.read_bytes(storage_path) == b"# Title\n"


def test_custom_absolute_and_relative_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    absolute_root = tmp_path / "absolute-uploads"
    absolute = FileStorage(absolute_root)
    collection_id = uuid4()
    document_id = uuid4()
    absolute_path = absolute.store(collection_id, document_id, "a.txt", b"abs")
    assert absolute.read_bytes(absolute_path) == b"abs"
    assert absolute.root == absolute_root.resolve()

    monkeypatch.setattr("app.storage.REPO_ROOT", tmp_path)
    relative = FileStorage("relative-uploads")
    relative_path = relative.store(uuid4(), uuid4(), "b.txt", b"rel")
    assert relative.root == (tmp_path / "relative-uploads").resolve()
    assert relative.read_bytes(relative_path) == b"rel"
    assert resolve_storage_root("relative-uploads") == relative.root


def test_filename_sanitization_strips_directories() -> None:
    assert sanitize_original_filename(r"..\..\secret.md") == "secret.md"
    assert sanitize_original_filename("../notes.txt") == "notes.txt"
    with pytest.raises(StoragePathError):
        sanitize_original_filename("..")
    with pytest.raises(StoragePathError):
        sanitize_original_filename("")


def test_resolve_rejects_traversal_and_absolute_paths(tmp_path: Path) -> None:
    storage = FileStorage(tmp_path / "uploads")
    collection_id = uuid4()
    document_id = uuid4()
    storage.store(collection_id, document_id, "ok.txt", b"ok")

    with pytest.raises(StoragePathError):
        storage.resolve("../outside.txt")
    with pytest.raises(StoragePathError):
        storage.resolve(f"{collection_id}/{document_id}/../../outside.txt")
    with pytest.raises(StoragePathError):
        storage.resolve(str(tmp_path / "outside.txt"))
    with pytest.raises(StoragePathError):
        storage.resolve(f"/{collection_id}/{document_id}/ok.txt")
    with pytest.raises(StoragePathError):
        storage.resolve(f"{collection_id}/../{document_id}/ok.txt")


def test_symlink_escape_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "uploads"
    storage = FileStorage(root)
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret.txt"
    secret.write_bytes(b"classified")

    collection_id = uuid4()
    document_id = uuid4()
    document_dir = root / str(collection_id) / str(document_id)
    document_dir.mkdir(parents=True)
    escaped = document_dir / "link.txt"
    escaped.symlink_to(secret)

    with pytest.raises(StoragePathError):
        storage.resolve(f"{collection_id}/{document_id}/link.txt")
    with pytest.raises(StoragePathError):
        storage.read_bytes(f"{collection_id}/{document_id}/link.txt")
    with pytest.raises(StoragePathError):
        storage.delete(f"{collection_id}/{document_id}/link.txt")
    assert secret.read_bytes() == b"classified"


def test_duplicate_destination_does_not_overwrite(tmp_path: Path) -> None:
    storage = FileStorage(tmp_path / "uploads")
    collection_id = uuid4()
    document_id = uuid4()
    storage_path = storage.store(collection_id, document_id, "same.txt", b"first")
    with pytest.raises(StorageConflictError):
        storage.store(collection_id, document_id, "same.txt", b"second")
    assert storage.read_bytes(storage_path) == b"first"


def test_failed_write_cleans_temp_and_partial_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage = FileStorage(tmp_path / "uploads")
    collection_id = uuid4()
    document_id = uuid4()

    def fail_fsync(fd: int) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("app.storage.os.fsync", fail_fsync)
    with pytest.raises(StorageError, match="Failed to store original file"):
        storage.store(collection_id, document_id, "broken.txt", b"payload")

    destination = storage.root / str(collection_id) / str(document_id) / "broken.txt"
    assert not destination.exists()
    temp_dir = storage.root / ".tmp"
    leftovers = list(temp_dir.glob("upload-*")) if temp_dir.exists() else []
    assert leftovers == []


def test_failed_publish_does_not_remove_existing_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage = FileStorage(tmp_path / "uploads")
    collection_id = uuid4()
    document_id = uuid4()
    storage_path = storage.store(collection_id, document_id, "keep.txt", b"original")
    real_exists = Path.exists
    skipped_precheck = {"done": False}

    def hide_existing_destination(self: Path) -> bool:
        if self.name == "keep.txt" and not skipped_precheck["done"]:
            skipped_precheck["done"] = True
            return False
        return real_exists(self)

    monkeypatch.setattr(Path, "exists", hide_existing_destination)
    with pytest.raises(StorageConflictError):
        storage.store(collection_id, document_id, "keep.txt", b"replacement")

    monkeypatch.undo()
    assert storage.read_bytes(storage_path) == b"original"
    leftovers = list((storage.root / ".tmp").glob("upload-*"))
    assert leftovers == []


def test_missing_file_and_delete_behavior(tmp_path: Path) -> None:
    storage = FileStorage(tmp_path / "uploads")
    collection_id = uuid4()
    document_id = uuid4()
    missing = f"{collection_id}/{document_id}/gone.txt"
    with pytest.raises(StorageNotFoundError):
        storage.read_bytes(missing)
    with pytest.raises(StorageNotFoundError):
        storage.delete(missing)

    storage_path = storage.store(collection_id, document_id, "gone.txt", b"bye")
    storage.delete(storage_path)
    with pytest.raises(StorageNotFoundError):
        storage.read_bytes(storage_path)
    assert not (storage.root / str(collection_id)).exists()


def test_store_accepts_binary_stream(tmp_path: Path) -> None:
    storage = FileStorage(tmp_path / "uploads")
    storage_path = storage.store(uuid4(), uuid4(), "stream.txt", io.BytesIO(b"stream"))
    assert storage.read_bytes(storage_path) == b"stream"


@pytest.mark.parametrize(
    "filename",
    [
        "",
        "   ",
        ".",
        "..",
        "bad\x00name.txt",
        "bad\nname.txt",
        "a" * 256,
    ],
)
def test_filename_edge_cases_are_rejected(filename: str) -> None:
    with pytest.raises(StoragePathError):
        sanitize_original_filename(filename)


def test_store_uses_sanitized_basename_only(tmp_path: Path) -> None:
    storage = FileStorage(tmp_path / "uploads")
    collection_id = uuid4()
    document_id = uuid4()
    storage_path = storage.store(
        collection_id, document_id, "../../etc/passwd", b"safe"
    )
    assert storage_path == f"{collection_id}/{document_id}/passwd"
    assert storage.read_bytes(storage_path) == b"safe"
    assert not (tmp_path / "etc" / "passwd").exists()


def test_symlinked_parent_directories_are_rejected(tmp_path: Path) -> None:
    root = tmp_path / "uploads"
    storage = FileStorage(root)
    collection_id = uuid4()
    document_id = uuid4()
    storage_path = storage.store(collection_id, document_id, "ok.txt", b"inside")

    outside = tmp_path / "outside"
    outside_doc = outside / str(document_id)
    outside_doc.mkdir(parents=True)
    (outside_doc / "ok.txt").write_bytes(b"classified")

    collection_dir = root / str(collection_id)
    backup = tmp_path / "collection-backup"
    collection_dir.rename(backup)
    collection_dir.symlink_to(outside, target_is_directory=True)

    with pytest.raises(StoragePathError):
        storage.resolve(storage_path)
    with pytest.raises(StoragePathError):
        storage.read_bytes(storage_path)
    with pytest.raises(StoragePathError):
        storage.delete(storage_path)
    with pytest.raises(StoragePathError):
        storage.store(collection_id, document_id, "other.txt", b"new")
    assert (outside_doc / "ok.txt").read_bytes() == b"classified"
    assert (backup / str(document_id) / "ok.txt").read_bytes() == b"inside"
    assert not (outside_doc / "other.txt").exists()


def test_temp_directory_symlink_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "uploads"
    root.mkdir()
    outside_tmp = tmp_path / "outside-tmp"
    outside_tmp.mkdir()
    (root / ".tmp").symlink_to(outside_tmp, target_is_directory=True)

    storage = FileStorage(root)
    with pytest.raises(StoragePathError):
        storage.store(uuid4(), uuid4(), "note.txt", b"payload")
    assert list(outside_tmp.iterdir()) == []


def test_store_rejects_symlink_destination(tmp_path: Path) -> None:
    root = tmp_path / "uploads"
    storage = FileStorage(root)
    collection_id = uuid4()
    document_id = uuid4()
    document_dir = root / str(collection_id) / str(document_id)
    document_dir.mkdir(parents=True)
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"classified")
    (document_dir / "link.txt").symlink_to(outside)

    with pytest.raises(StorageConflictError):
        storage.store(collection_id, document_id, "link.txt", b"replacement")
    assert outside.read_bytes() == b"classified"
    assert (document_dir / "link.txt").is_symlink()


def _swap_directory_for_symlink(directory: Path, outside: Path, backup: Path) -> None:
    directory.rename(backup)
    directory.symlink_to(outside, target_is_directory=True)


def test_read_keeps_opened_directory_after_parent_swap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage = FileStorage(tmp_path / "uploads")
    collection_id = uuid4()
    document_id = uuid4()
    storage_path = storage.store(collection_id, document_id, "guide.md", b"original")

    outside = tmp_path / "outside-doc"
    outside.mkdir()
    (outside / "guide.md").write_bytes(b"attacker")
    backup = tmp_path / "document-backup"
    document_dir = storage.root / str(collection_id) / str(document_id)
    real_open = os.open
    swapped = {"done": False}

    def swapping_open(
        path: str | bytes | os.PathLike[str],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        fd = real_open(path, flags, mode, dir_fd=dir_fd)
        if (
            not swapped["done"]
            and dir_fd is not None
            and path == str(document_id)
            and flags & os.O_DIRECTORY
        ):
            swapped["done"] = True
            _swap_directory_for_symlink(document_dir, outside, backup)
        return fd

    monkeypatch.setattr("app.storage.os.open", swapping_open)
    assert storage.read_bytes(storage_path) == b"original"
    assert (outside / "guide.md").read_bytes() == b"attacker"
    assert (backup / "guide.md").read_bytes() == b"original"


def test_delete_keeps_opened_directory_after_parent_swap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage = FileStorage(tmp_path / "uploads")
    collection_id = uuid4()
    document_id = uuid4()
    storage_path = storage.store(collection_id, document_id, "guide.md", b"original")

    outside = tmp_path / "outside-doc"
    outside.mkdir()
    (outside / "guide.md").write_bytes(b"attacker")
    backup = tmp_path / "document-backup"
    document_dir = storage.root / str(collection_id) / str(document_id)
    real_open = os.open
    swapped = {"done": False}

    def swapping_open(
        path: str | bytes | os.PathLike[str],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        fd = real_open(path, flags, mode, dir_fd=dir_fd)
        if (
            not swapped["done"]
            and dir_fd is not None
            and path == str(document_id)
            and flags & os.O_DIRECTORY
        ):
            swapped["done"] = True
            _swap_directory_for_symlink(document_dir, outside, backup)
        return fd

    monkeypatch.setattr("app.storage.os.open", swapping_open)
    storage.delete(storage_path)
    assert not (backup / "guide.md").exists()
    assert (outside / "guide.md").read_bytes() == b"attacker"


def test_store_publishes_into_opened_directory_after_parent_swap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage = FileStorage(tmp_path / "uploads")
    collection_id = uuid4()
    document_id = uuid4()
    storage.store(collection_id, document_id, "seed.txt", b"seed")

    outside = tmp_path / "outside-doc"
    outside.mkdir()
    backup = tmp_path / "document-backup"
    document_dir = storage.root / str(collection_id) / str(document_id)
    real_open = os.open
    swapped = {"done": False}

    def swapping_open(
        path: str | bytes | os.PathLike[str],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        fd = real_open(path, flags, mode, dir_fd=dir_fd)
        if (
            not swapped["done"]
            and dir_fd is not None
            and path == str(document_id)
            and flags & os.O_DIRECTORY
        ):
            swapped["done"] = True
            _swap_directory_for_symlink(document_dir, outside, backup)
        return fd

    monkeypatch.setattr("app.storage.os.open", swapping_open)
    storage_path = storage.store(collection_id, document_id, "new.txt", b"safe")
    assert storage_path == f"{collection_id}/{document_id}/new.txt"
    assert (backup / "new.txt").read_bytes() == b"safe"
    assert not (outside / "new.txt").exists()
