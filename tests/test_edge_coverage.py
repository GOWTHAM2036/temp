from __future__ import annotations

import io
import sys
import types

from fastapi.testclient import TestClient

from app.api import routes
from app.evaluation.metrics import (
    answer_relevance,
    context_relevance,
    reciprocal_rank,
    retrieval_precision,
    retrieval_recall,
)
from app.main import create_app
from app.models.schemas import RawDocument
from app.rag.chunking import ChunkingConfig, DocumentChunker
from app.rag.document_loaders import DocumentLoader


def test_metric_edge_cases() -> None:
    assert retrieval_precision([], {"c1"}, k=2) == 0.0
    assert retrieval_recall(["c1"], set(), k=1) == 0.0
    assert reciprocal_rank(["c3"], {"c1"}) == 0.0
    assert context_relevance("", ["text"]) == 0.0
    assert answer_relevance("", "answer") == 0.0
    try:
        retrieval_precision(["c1"], {"c1"}, k=0)
    except ValueError as exc:
        assert "positive" in str(exc)
    else:
        raise AssertionError("k=0 was accepted")


def test_chunking_config_validation_and_short_tail_merge() -> None:
    for kwargs in ({"chunk_size": 0}, {"chunk_size": 10, "chunk_overlap": 10}):
        try:
            ChunkingConfig(**kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid chunk config was accepted")

    doc = RawDocument(
        document_id="short",
        filename="short.txt",
        text=("alpha beta gamma. " * 20) + "tiny",
    )
    chunks = DocumentChunker(
        ChunkingConfig(chunk_size=120, chunk_overlap=20, min_chunk_size=80)
    ).chunk([doc])

    assert chunks[-1].metadata.end_char == len(doc.text.strip())


def test_loader_utilities_and_empty_pdf(monkeypatch, tmp_path) -> None:
    class EmptyPage:
        def extract_text(self) -> str:
            return ""

    class FakeReader:
        def __init__(self, _: str) -> None:
            self.pages = [EmptyPage()]

    monkeypatch.setitem(sys.modules, "pypdf", types.SimpleNamespace(PdfReader=FakeReader))
    path = tmp_path / "empty.pdf"
    path.write_bytes(b"%PDF")

    try:
        DocumentLoader().load_path(path, document_id="empty")
    except ValueError as exc:
        assert "extractable text" in str(exc)
    else:
        raise AssertionError("empty pdf was accepted")

    assert DocumentLoader.detect_extension("upload", "text/plain") in {".txt", ".ksh"}
    assert DocumentLoader.bytes_to_text(b"hello") == "hello"


def test_api_rejects_bad_upload_and_deletes_with_query_parameter() -> None:
    routes._container = None
    client = TestClient(create_app())

    bad = client.post(
        "/upload",
        files={"file": ("bad.exe", io.BytesIO(b"bad"), "application/octet-stream")},
    )
    assert bad.status_code == 400

    upload = client.post(
        "/upload",
        files={"file": ("delete.txt", io.BytesIO(b"Delete query route context."), "text/plain")},
    )
    document_id = upload.json()["document_id"]

    deleted = client.delete("/documents", params={"document_id": document_id})

    assert deleted.status_code == 200
