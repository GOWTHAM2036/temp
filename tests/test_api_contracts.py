from fastapi.testclient import TestClient

from app.main import create_app


def test_health_endpoint_reports_ready() -> None:
    client = TestClient(create_app())

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_chat_rejects_blank_message() -> None:
    client = TestClient(create_app())

    response = client.post("/chat", json={"message": "   "})

    assert response.status_code == 422
