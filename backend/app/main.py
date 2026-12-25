from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.ask import router as ask_router
from app.api.collections import router as collections_router
from app.api.documents import router as documents_router
from app.api.health import router as health_router
from app.config import get_settings
from app.db import close_pool, open_pool
from app.ingest.recovery import recover_startup_ingestions

settings = get_settings()


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    open_pool()
    try:
        recover_startup_ingestions()
        yield
    finally:
        close_pool()


app = FastAPI(title="DocuMind", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(health_router)
app.include_router(collections_router)
app.include_router(documents_router)
app.include_router(ask_router)
