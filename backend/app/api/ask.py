"""Ask HTTP routes."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any
from uuid import UUID

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from app.agent.schemas import AskRequest, AskResult
from app.agent.service import ask_collection as run_ask
from app.agent.service import prepare_ask, stream_ask
from app.api.errors import http_error

router = APIRouter()


@router.post(
    "/api/collections/{collection_id}/ask",
    response_model=AskResult,
)
def ask_collection_route(collection_id: UUID, payload: AskRequest) -> AskResult:
    try:
        return run_ask(collection_id, payload.question)
    except Exception as exc:
        raise http_error(exc, fallback="Ask operation failed") from exc


@router.post("/api/collections/{collection_id}/ask/stream")
def ask_stream_route(collection_id: UUID, payload: AskRequest) -> StreamingResponse:
    """Stream Server-Sent Events: one `step` per finished agent node, then `result`."""
    try:
        prepared = prepare_ask(collection_id, payload.question)
    except Exception as exc:
        raise http_error(exc, fallback="Ask operation failed") from exc
    return StreamingResponse(
        _sse(prepared, collection_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _sse(prepared: Any, collection_id: UUID) -> Iterator[str]:
    try:
        for event in stream_ask(prepared):
            yield _frame(event)
    except Exception as exc:
        detail = http_error(exc, fallback="Ask operation failed").detail
        yield _frame({"type": "error", "detail": detail})


def _frame(event: dict[str, Any]) -> str:
    return f"data: {json.dumps(event)}\n\n"
