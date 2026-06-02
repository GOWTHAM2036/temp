from __future__ import annotations

import sys
import types

import pytest

from app.embeddings.providers import GoogleGeminiEmbeddingProvider
from app.rag.answering import GeminiGenerator, GroundedAnswerPolicy
from app.rag.document_loaders import DocumentLoader, TesseractOCRProvider
from app.retrievers.reranking import CrossEncoderReranker
from app.retrievers.vector_store import ChromaVectorStore


def test_gemini_embedding_adapter_raises_when_dependency_missing(monkeypatch) -> None:
    original = sys.modules.pop("langchain_google_genai", None)
    monkeypatch.setattr("builtins.__import__", _blocked_import("langchain_google_genai"))
    provider = GoogleGeminiEmbeddingProvider("key", "model")

    with pytest.raises(RuntimeError, match="Gemini embeddings"):
        provider.embed_documents(["hello"])

    if original is not None:
        sys.modules["langchain_google_genai"] = original


def test_gemini_generator_raises_when_dependency_missing(monkeypatch) -> None:
    monkeypatch.setattr("builtins.__import__", _blocked_import("langchain_google_genai"))

    with pytest.raises(RuntimeError, match="Gemini generation"):
        import asyncio

        asyncio.run(GeminiGenerator("key", "model").generate("prompt"))


def test_cross_encoder_raises_when_dependency_missing(monkeypatch) -> None:
    monkeypatch.setattr("builtins.__import__", _blocked_import("sentence_transformers"))

    with pytest.raises(RuntimeError, match="Cross-encoder"):
        CrossEncoderReranker()


def test_chroma_store_raises_when_dependency_missing(monkeypatch) -> None:
    monkeypatch.setattr("builtins.__import__", _blocked_import("chromadb"))

    with pytest.raises(RuntimeError, match="Chroma"):
        ChromaVectorStore(embedding_provider=object(), persist_directory="storage/test")


def test_pdf_loader_with_fake_reader(monkeypatch, tmp_path) -> None:
    class FakePage:
        def extract_text(self) -> str:
            return "Page text"

    class FakeReader:
        def __init__(self, _: str) -> None:
            self.pages = [FakePage()]

    fake_module = types.SimpleNamespace(PdfReader=FakeReader)
    monkeypatch.setitem(sys.modules, "pypdf", fake_module)
    path = tmp_path / "paper.pdf"
    path.write_bytes(b"%PDF")

    docs = DocumentLoader().load_path(path, document_id="pdf1")

    assert docs[0].metadata["page_number"] == 1
    assert docs[0].source_type == "pdf"


def test_docx_loader_with_fake_document(monkeypatch, tmp_path) -> None:
    class Paragraph:
        text = "Doc paragraph"

    class FakeDocument:
        def __init__(self, _: str) -> None:
            self.paragraphs = [Paragraph()]

    fake_module = types.SimpleNamespace(Document=FakeDocument)
    monkeypatch.setitem(sys.modules, "docx", fake_module)
    path = tmp_path / "brief.docx"
    path.write_bytes(b"docx")

    doc = DocumentLoader().load_path(path, document_id="docx1")[0]

    assert doc.source_type == "docx"
    assert "paragraph" in doc.text


def test_ocr_provider_requires_dependencies(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr("builtins.__import__", _blocked_import("pytesseract"))

    with pytest.raises(RuntimeError, match="OCR requires"):
        TesseractOCRProvider().extract_text(tmp_path / "scan.png")


def test_grounded_policy_handles_low_confidence() -> None:
    response = GroundedAnswerPolicy(min_confidence=0.95).compose_grounded_answer(
        "What is retrieval?",
        [],
        "trace",
    )

    assert response.confidence == 0.0


def _blocked_import(blocked_name: str):
    original_import = __import__

    def import_hook(name, globals=None, locals=None, fromlist=(), level=0):
        if name == blocked_name or name.startswith(f"{blocked_name}."):
            raise ImportError(blocked_name)
        return original_import(name, globals, locals, fromlist, level)

    return import_hook
