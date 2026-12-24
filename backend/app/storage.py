"""Secure local storage for original uploaded documents."""

from __future__ import annotations

import errno
import os
import secrets
import shutil
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO
from uuid import UUID

from app.config import REPO_ROOT, get_settings

MAX_FILENAME_LENGTH = 255
TEMP_DIR_NAME = ".tmp"
FILE_MODE = 0o600
DIR_MODE = 0o700
_READ_CHUNK_SIZE = 1024 * 1024

_DIR_OPEN_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
_FILE_READ_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
_FILE_CREATE_FLAGS = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC


class StorageError(Exception):
    """Base error for original-file storage failures."""


class StoragePathError(StorageError):
    """Raised when a storage path is unsafe or escapes the storage root."""


class StorageNotFoundError(StorageError):
    """Raised when a stored file does not exist."""


class StorageConflictError(StorageError):
    """Raised when a destination file already exists."""


def resolve_storage_root(root: Path | str | None = None) -> Path:
    """Return an absolute storage root, resolving relative paths from the repo."""
    if root is None:
        path = get_settings().upload_dir
    else:
        path = Path(root)
        if not str(path).strip():
            raise StoragePathError("Storage root is required")
        if not path.is_absolute():
            path = REPO_ROOT / path
    resolved = path.resolve()
    if resolved.exists() and not resolved.is_dir():
        raise StoragePathError("Storage root must be a directory")
    return resolved


def sanitize_original_filename(filename: str) -> str:
    """Return a basename-only filename safe to persist on disk."""
    if not isinstance(filename, str) or "\x00" in filename:
        raise StoragePathError("Invalid original filename")
    normalized = filename.replace("\\", "/").strip()
    name = Path(normalized).name
    if name in {"", ".", ".."}:
        raise StoragePathError("Invalid original filename")
    if "/" in name or "\\" in name:
        raise StoragePathError("Invalid original filename")
    if any(ord(char) < 32 for char in name):
        raise StoragePathError("Invalid original filename")
    if len(name) > MAX_FILENAME_LENGTH:
        raise StoragePathError("Original filename is too long")
    return name


def build_storage_path(
    collection_id: UUID,
    document_id: UUID,
    filename: str,
) -> str:
    safe_name = sanitize_original_filename(filename)
    return f"{collection_id}/{document_id}/{safe_name}"


class FileStorage:
    """Store, resolve, and delete original documents under one storage root."""

    def __init__(self, root: Path | str | None = None) -> None:
        self.root = resolve_storage_root(root)

    def store(
        self,
        collection_id: UUID,
        document_id: UUID,
        filename: str,
        content: bytes | BinaryIO,
    ) -> str:
        storage_path = build_storage_path(collection_id, document_id, filename)
        relative = self._validate_relative_path(storage_path)
        collection_name, document_name, stored_name = relative.parts

        with self._open_root_fd(create=True) as root_fd:
            with self._open_directory(
                root_fd, collection_name, create=True
            ) as collection_fd:
                with self._open_directory(
                    collection_fd, document_name, create=True
                ) as document_fd:
                    self._reject_existing_destination(document_fd, stored_name)
                    self._store_exclusive(root_fd, document_fd, stored_name, content)
        return storage_path

    def resolve(self, storage_path: str) -> Path:
        relative = self._validate_relative_path(storage_path)
        collection_name, document_name, stored_name = relative.parts
        intended = self.root / relative

        try:
            with self._open_root_fd(create=False) as root_fd:
                collection_fd = self._open_directory_fd(
                    root_fd, collection_name, missing_ok=True
                )
                if collection_fd is None:
                    return intended
                try:
                    document_fd = self._open_directory_fd(
                        collection_fd, document_name, missing_ok=True
                    )
                    if document_fd is None:
                        return intended
                    try:
                        self._reject_symlink_component(document_fd, stored_name)
                    finally:
                        os.close(document_fd)
                finally:
                    os.close(collection_fd)
        except StorageNotFoundError:
            return intended
        return intended

    def read_bytes(self, storage_path: str) -> bytes:
        relative = self._validate_relative_path(storage_path)
        collection_name, document_name, stored_name = relative.parts

        with self._open_root_fd(create=False) as root_fd:
            with self._open_directory(
                root_fd, collection_name, create=False
            ) as collection_fd:
                with self._open_directory(
                    collection_fd, document_name, create=False
                ) as document_fd:
                    file_fd = self._open_regular_file(document_fd, stored_name)
                    try:
                        return self._read_fd(file_fd)
                    except OSError as exc:
                        raise StorageError("Failed to read stored file") from exc
                    finally:
                        os.close(file_fd)

    def delete(self, storage_path: str) -> None:
        relative = self._validate_relative_path(storage_path)
        collection_name, document_name, stored_name = relative.parts

        with self._open_root_fd(create=False) as root_fd:
            with self._open_directory(
                root_fd, collection_name, create=False
            ) as collection_fd:
                with self._open_directory(
                    collection_fd, document_name, create=False
                ) as document_fd:
                    file_fd = self._open_regular_file(document_fd, stored_name)
                    os.close(file_fd)
                    try:
                        os.unlink(stored_name, dir_fd=document_fd)
                    except FileNotFoundError as exc:
                        raise StorageNotFoundError("Stored file not found") from exc
                    except OSError as exc:
                        raise StorageError("Failed to delete stored file") from exc
                self._remove_empty_directory(collection_fd, document_name)
            self._remove_empty_directory(root_fd, collection_name)

    def _validate_relative_path(self, storage_path: str) -> Path:
        if not isinstance(storage_path, str) or not storage_path.strip():
            raise StoragePathError("Storage path is required")
        if "\x00" in storage_path:
            raise StoragePathError("Storage path is invalid")
        raw = Path(storage_path)
        if raw.is_absolute() or storage_path.startswith(("/", "\\")):
            raise StoragePathError("Storage path must be relative")
        parts = Path(storage_path.replace("\\", "/")).parts
        if len(parts) != 3:
            raise StoragePathError("Storage path must identify one stored file")
        if any(part in {"", ".", ".."} for part in parts):
            raise StoragePathError("Storage path contains an invalid component")
        try:
            UUID(parts[0])
            UUID(parts[1])
        except ValueError as exc:
            raise StoragePathError(
                "Storage path must start with collection and document IDs"
            ) from exc
        sanitize_original_filename(parts[2])
        return Path(*parts)

    @contextmanager
    def _open_root_fd(self, *, create: bool) -> Iterator[int]:
        fd = self._open_root(create=create)
        try:
            yield fd
        finally:
            os.close(fd)

    def _open_root(self, *, create: bool) -> int:
        try:
            return os.open(self.root, _DIR_OPEN_FLAGS)
        except FileNotFoundError:
            if not create:
                raise StorageNotFoundError("Stored file not found") from None
            try:
                self.root.mkdir(parents=True, mode=DIR_MODE, exist_ok=True)
            except OSError as exc:
                raise StorageError("Failed to create storage directory") from exc
            try:
                return os.open(self.root, _DIR_OPEN_FLAGS)
            except OSError as exc:
                raise self._error_for_directory_open(exc) from exc
        except OSError as exc:
            raise self._error_for_directory_open(exc) from exc

    @contextmanager
    def _open_directory(
        self, parent_fd: int, name: str, *, create: bool
    ) -> Iterator[int]:
        fd = self._open_directory_fd(parent_fd, name, create=create, missing_ok=False)
        assert fd is not None
        try:
            yield fd
        finally:
            os.close(fd)

    def _open_directory_fd(
        self,
        parent_fd: int,
        name: str,
        *,
        create: bool = False,
        missing_ok: bool = False,
    ) -> int | None:
        try:
            return self._open_directory_nofollow(parent_fd, name)
        except FileNotFoundError:
            if create:
                try:
                    os.mkdir(name, DIR_MODE, dir_fd=parent_fd)
                except FileExistsError:
                    pass
                except OSError as exc:
                    raise StorageError("Failed to create storage directory") from exc
                try:
                    return self._open_directory_nofollow(parent_fd, name)
                except OSError as exc:
                    raise self._error_for_directory_open(exc) from exc
            if missing_ok:
                return None
            raise StorageNotFoundError("Stored file not found") from None
        except OSError as exc:
            raise self._error_for_directory_open(exc) from exc

    def _open_directory_nofollow(self, parent_fd: int, name: str) -> int:
        fd = os.open(name, _DIR_OPEN_FLAGS, dir_fd=parent_fd)
        try:
            mode = os.fstat(fd).st_mode
            if not stat.S_ISDIR(mode):
                raise StoragePathError("Storage path must refer to a directory")
        except Exception:
            os.close(fd)
            raise
        return fd

    def _reject_existing_destination(self, document_fd: int, name: str) -> None:
        try:
            info = os.stat(name, dir_fd=document_fd, follow_symlinks=False)
        except FileNotFoundError:
            return
        except OSError as exc:
            raise StorageError("Failed to inspect stored file") from exc
        if stat.S_ISLNK(info.st_mode) or stat.S_ISREG(info.st_mode):
            raise StorageConflictError("Stored file already exists")
        raise StoragePathError("Storage path must refer to a file")

    def _store_exclusive(
        self,
        root_fd: int,
        document_fd: int,
        stored_name: str,
        content: bytes | BinaryIO,
    ) -> None:
        with self._open_directory(root_fd, TEMP_DIR_NAME, create=True) as temp_fd:
            temp_name, temp_file_fd = self._create_temp_file(temp_fd)
            try:
                try:
                    self._write_fd(temp_file_fd, content)
                finally:
                    os.close(temp_file_fd)
                try:
                    os.link(
                        temp_name,
                        stored_name,
                        src_dir_fd=temp_fd,
                        dst_dir_fd=document_fd,
                        follow_symlinks=False,
                    )
                except FileExistsError as exc:
                    raise StorageConflictError("Stored file already exists") from exc
            except StorageError:
                raise
            except OSError as exc:
                raise StorageError("Failed to store original file") from exc
            finally:
                try:
                    os.unlink(temp_name, dir_fd=temp_fd)
                except OSError:
                    pass

    def _create_temp_file(self, temp_fd: int) -> tuple[str, int]:
        for _ in range(16):
            temp_name = f"upload-{secrets.token_hex(16)}"
            try:
                fd = os.open(
                    temp_name,
                    _FILE_CREATE_FLAGS,
                    FILE_MODE,
                    dir_fd=temp_fd,
                )
            except FileExistsError:
                continue
            except OSError as exc:
                raise StorageError("Failed to create temporary upload file") from exc
            try:
                os.fchmod(fd, FILE_MODE)
            except OSError as exc:
                os.close(fd)
                try:
                    os.unlink(temp_name, dir_fd=temp_fd)
                except OSError:
                    pass
                raise StorageError("Failed to create temporary upload file") from exc
            return temp_name, fd
        raise StorageError("Failed to create temporary upload file")

    def _write_fd(self, fd: int, content: bytes | BinaryIO) -> None:
        with os.fdopen(os.dup(fd), "wb") as handle:
            if isinstance(content, bytes):
                handle.write(content)
            else:
                shutil.copyfileobj(content, handle, _READ_CHUNK_SIZE)
            handle.flush()
            os.fsync(handle.fileno())

    def _open_regular_file(self, document_fd: int, name: str) -> int:
        try:
            fd = os.open(name, _FILE_READ_FLAGS, dir_fd=document_fd)
        except FileNotFoundError as exc:
            raise StorageNotFoundError("Stored file not found") from exc
        except OSError as exc:
            raise self._error_for_file_open(exc) from exc
        try:
            info = os.fstat(fd)
            if stat.S_ISLNK(info.st_mode):
                raise StoragePathError("Storage path escapes the storage root")
            if not stat.S_ISREG(info.st_mode):
                raise StoragePathError("Storage path must refer to a file")
        except Exception:
            os.close(fd)
            raise
        return fd

    def _reject_symlink_component(self, directory_fd: int, name: str) -> None:
        try:
            info = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        except FileNotFoundError:
            return
        except OSError as exc:
            raise StorageError("Failed to inspect stored file") from exc
        if stat.S_ISLNK(info.st_mode):
            raise StoragePathError("Storage path escapes the storage root")

    def _read_fd(self, fd: int) -> bytes:
        chunks: list[bytes] = []
        while True:
            chunk = os.read(fd, _READ_CHUNK_SIZE)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)

    def _remove_empty_directory(self, parent_fd: int, name: str) -> None:
        try:
            os.rmdir(name, dir_fd=parent_fd)
        except OSError:
            return

    def _error_for_directory_open(self, exc: OSError) -> StorageError:
        if exc.errno in {errno.ELOOP, errno.ENOTDIR, errno.EEXIST}:
            return StoragePathError("Storage path escapes the storage root")
        if isinstance(exc, FileNotFoundError):
            return StorageNotFoundError("Stored file not found")
        return StorageError("Failed to open storage directory")

    def _error_for_file_open(self, exc: OSError) -> StorageError:
        if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
            return StoragePathError("Storage path escapes the storage root")
        return StorageError("Failed to read stored file")
