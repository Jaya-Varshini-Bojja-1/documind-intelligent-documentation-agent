from app.main import app
from fastapi.testclient import TestClient

client = TestClient(app)


def test_health_returns_ok_without_database() -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "documind"}


def test_ready_returns_503_when_database_is_unreachable(monkeypatch) -> None:
    monkeypatch.setattr(
        "app.api.health.check_database_ready",
        lambda: {
            "ready": False,
            "postgres": "unavailable",
            "pgvector": "unavailable",
            "schema": "unavailable",
        },
    )
    response = client.get("/api/ready")
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "unavailable"
    assert body["schema"] == "unavailable"
    assert "documind:documind" not in response.text
    assert "postgresql://" not in response.text


def test_ready_returns_200_when_database_check_succeeds(monkeypatch) -> None:
    monkeypatch.setattr(
        "app.api.health.check_database_ready",
        lambda: {
            "ready": True,
            "postgres": "ok",
            "pgvector": "ok",
            "schema": "ok",
        },
    )
    response = client.get("/api/ready")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "postgres": "ok",
        "pgvector": "ok",
        "schema": "ok",
    }
