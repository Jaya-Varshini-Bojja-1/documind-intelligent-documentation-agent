import pytest
from app.main import app
from fastapi.testclient import TestClient


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr("app.main.recover_startup_ingestions", lambda: 0)
    with TestClient(app) as test_client:
        yield test_client


def test_health_returns_ok_without_database(client: TestClient) -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "documind"}


def test_ready_returns_503_when_database_is_unreachable(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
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


def test_ready_returns_200_when_database_check_succeeds(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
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


def test_startup_recovery_failure_prevents_application_startup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_recovery() -> int:
        raise RuntimeError("startup recovery failed")

    monkeypatch.setattr("app.main.recover_startup_ingestions", fail_recovery)
    with pytest.raises(RuntimeError, match="startup recovery failed"):
        with TestClient(app):
            pass
