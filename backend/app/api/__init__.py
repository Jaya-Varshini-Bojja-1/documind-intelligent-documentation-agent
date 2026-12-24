"""HTTP routers for the DocuMind API."""

from app.api.collections import router as collections_router
from app.api.documents import router as documents_router
from app.api.health import router as health_router

__all__ = ["collections_router", "documents_router", "health_router"]
