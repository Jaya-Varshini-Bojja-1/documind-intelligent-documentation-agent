"""Ask HTTP routes."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter

from app.agent.schemas import AskRequest, AskResult
from app.agent.service import ask_collection
from app.api.errors import http_error

router = APIRouter()


@router.post(
    "/api/collections/{collection_id}/ask",
    response_model=AskResult,
)
def ask_collection_route(collection_id: UUID, payload: AskRequest) -> AskResult:
    try:
        return ask_collection(collection_id, payload.question)
    except Exception as exc:
        raise http_error(exc, fallback="Ask operation failed") from exc
