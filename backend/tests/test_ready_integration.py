import pytest
from app.db import check_database_ready
from app.main import app
from fastapi.testclient import TestClient


@pytest.mark.integration
def test_ready_against_compose_postgres() -> None:
    status = check_database_ready()
    if not status["ready"]:
        pytest.skip("Compose Postgres with pgvector is not available")

    response = TestClient(app).get("/api/ready")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "postgres": "ok",
        "pgvector": "ok",
    }
    assert "postgresql://" not in response.text
