import pytest
from app.db import check_database_ready
from app.main import app
from fastapi.testclient import TestClient

from tests.conftest import postgres_available


@pytest.mark.integration
def test_ready_against_compose_postgres(postgres_ready) -> None:
    if not postgres_available():
        pytest.skip("Compose Postgres with pgvector is not available")

    status = check_database_ready()
    assert status["ready"] is True
    response = TestClient(app).get("/api/ready")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "postgres": "ok",
        "pgvector": "ok",
        "schema": "ok",
    }
    assert "postgresql://" not in response.text
