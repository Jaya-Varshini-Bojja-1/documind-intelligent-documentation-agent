"""Collection HTTP routes."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.errors import http_error
from app.api.schemas import CollectionResponse
from app.repositories import get_default_collection

router = APIRouter()


@router.get("/api/collections/default", response_model=CollectionResponse)
def read_default_collection() -> CollectionResponse:
    try:
        collection = get_default_collection()
    except Exception as exc:
        raise http_error(exc) from exc
    return CollectionResponse.from_collection(collection)
