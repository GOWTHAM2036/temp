from __future__ import annotations

import io

from fastapi.testclient import TestClient

from app.api import routes
from app.main import create_app


def test_upload_search_chat_and_delete_flow() -> None:
    routes._container = None
    client = TestClient(create_app())

    upload = client.post(
        "/upload",
        files={"file": ("ai.txt", io.BytesIO(b"Gemini answers must cite retrieved context."), "text/plain")},
    )
    assert upload.status_code == 200
    document_id = upload.json()["document_id"]

    documents = client.get("/documents")
    assert documents.status_code == 200
    assert documents.json()[0]["document_id"] == document_id

    search = client.post("/search", json={"query": "Gemini cite context", "top_k": 3})
    assert search.status_code == 200
    assert search.json()["results"]

    chat = client.post("/chat", json={"message": "How should Gemini answer?", "session_id": "s2"})
    assert chat.status_code == 200
    assert chat.json()["citations"]

    deleted = client.delete(f"/documents/{document_id}")
    assert deleted.status_code == 200


def test_chat_stream_returns_plain_text() -> None:
    routes._container = None
    client = TestClient(create_app())
    client.post(
        "/upload",
        files={"file": ("policy.txt", io.BytesIO(b"Retrieval validation prevents weak answers."), "text/plain")},
    )

    response = client.post(
        "/chat",
        json={"message": "What prevents weak answers?", "session_id": "stream", "stream": True},
    )

    assert response.status_code == 200
    assert "Retrieval" in response.text or "uploaded documents" in response.text
