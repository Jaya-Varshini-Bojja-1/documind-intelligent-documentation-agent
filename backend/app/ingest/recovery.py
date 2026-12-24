"""Startup and runtime recovery for interrupted document ingestions."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta

from app.config import get_settings
from app.db import transaction
from app.ingest.registry import ACTIVE_INGESTIONS, ActiveIngestionRegistry
from app.repositories import (
    Document,
    NotFoundError,
    delete_chunks,
    get_document,
    list_pending_documents,
    update_document,
)

logger = logging.getLogger(__name__)

INTERRUPTED_ERROR_MESSAGE = "Ingestion was interrupted"


def recover_startup_ingestions() -> int:
    """Fail every leftover pending document from a previous process.

    Heartbeat age is ignored. Partial chunks are deleted and original files
    are retained.
    """
    recovered = 0
    for document in list_pending_documents():
        if _interrupt_pending_document(document, require_inactive=False):
            recovered += 1
    if recovered:
        logger.warning(
            "Marked leftover pending documents as interrupted",
            extra={"recovered": recovered},
        )
    return recovered


def recover_inactive_ingestions(
    *,
    timeout_seconds: int | None = None,
    registry: ActiveIngestionRegistry | None = None,
    now: datetime | None = None,
) -> int:
    """Fail inactive pending documents whose heartbeat has gone silent.

    Active ingestions in this process are never interrupted, even if the
    heartbeat is older than the timeout or the document has been pending for
    a long time.
    """
    resolved_timeout = (
        timeout_seconds
        if timeout_seconds is not None
        else get_settings().pending_heartbeat_timeout_seconds
    )
    active = registry if registry is not None else ACTIVE_INGESTIONS
    current_time = now if now is not None else datetime.now(UTC)
    recovered = 0
    for document in list_pending_documents():
        if _interrupt_pending_document(
            document,
            require_inactive=True,
            registry=active,
            timeout_seconds=resolved_timeout,
            now=current_time,
        ):
            recovered += 1
    if recovered:
        logger.warning(
            "Marked inactive pending documents as interrupted",
            extra={"recovered": recovered},
        )
    return recovered


def _interrupt_pending_document(
    document: Document,
    *,
    require_inactive: bool,
    registry: ActiveIngestionRegistry | None = None,
    timeout_seconds: int | None = None,
    now: datetime | None = None,
) -> bool:
    active = registry if registry is not None else ACTIVE_INGESTIONS
    with active.locked():
        try:
            current = get_document(document.collection_id, document.id)
        except NotFoundError:
            return False
        if current.status != "pending":
            return False
        if require_inactive:
            if active.contains(current.id):
                return False
            if timeout_seconds is None or now is None:
                raise RuntimeError("Runtime recovery requires a heartbeat timeout")
            if not _heartbeat_is_silent(
                current,
                timeout_seconds=timeout_seconds,
                now=now,
            ):
                return False
        _fail_interrupted_document(current)
        return True


def _fail_interrupted_document(document: Document) -> None:
    with transaction() as connection:
        delete_chunks(
            document.collection_id,
            document.id,
            connection=connection,
        )
        update_document(
            document.collection_id,
            document.id,
            status="failed",
            error_message=INTERRUPTED_ERROR_MESSAGE,
            connection=connection,
        )


def _heartbeat_is_silent(
    document: Document,
    *,
    timeout_seconds: int,
    now: datetime,
) -> bool:
    heartbeat = document.ingestion_heartbeat_at
    if heartbeat is None:
        return True
    if heartbeat.tzinfo is None:
        heartbeat = heartbeat.replace(tzinfo=UTC)
    return now - heartbeat >= timedelta(seconds=timeout_seconds)
