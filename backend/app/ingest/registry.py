"""In-process registry of ingestions owned by the current process."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from uuid import UUID


class ActiveIngestionRegistry:
    """Track document IDs currently being ingested in this process."""

    def __init__(self) -> None:
        self._document_ids: set[UUID] = set()
        self._lock = threading.RLock()

    @contextmanager
    def locked(self) -> Iterator[None]:
        """Serialize registration, active checks, and recovery transitions."""
        with self._lock:
            yield

    def add(self, document_id: UUID) -> None:
        with self._lock:
            self._document_ids.add(document_id)

    def discard(self, document_id: UUID) -> None:
        with self._lock:
            self._document_ids.discard(document_id)

    def contains(self, document_id: UUID) -> bool:
        with self._lock:
            return document_id in self._document_ids

    def snapshot(self) -> frozenset[UUID]:
        with self._lock:
            return frozenset(self._document_ids)

    def clear(self) -> None:
        with self._lock:
            self._document_ids.clear()

    @contextmanager
    def track(self, document_id: UUID) -> Iterator[None]:
        self.add(document_id)
        try:
            yield
        finally:
            self.discard(document_id)


ACTIVE_INGESTIONS = ActiveIngestionRegistry()
