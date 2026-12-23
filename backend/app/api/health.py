from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.db import check_database_ready

router = APIRouter()


@router.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "documind"}


@router.get("/api/ready")
def ready() -> JSONResponse:
    result = check_database_ready()
    payload = {
        "status": "ok" if result["ready"] else "unavailable",
        "postgres": result["postgres"],
        "pgvector": result["pgvector"],
        "schema": result["schema"],
    }
    return JSONResponse(
        status_code=200 if result["ready"] else 503,
        content=payload,
    )
