from app.models.schemas import RawDocument
from app.rag.chunking import ChunkingConfig, DocumentChunker


def test_chunker_preserves_required_metadata() -> None:
    doc = RawDocument(
        document_id="doc1",
        filename="guide.txt",
        title="Guide",
        text="Intro\n\nSection A\nLangGraph retrieval is useful. " * 30,
        metadata={"page_number": 3, "section": "Section A"},
    )

    chunks = DocumentChunker(ChunkingConfig(chunk_size=180, chunk_overlap=40)).chunk([doc])

    assert chunks
    assert chunks[0].metadata.filename == "guide.txt"
    assert chunks[0].metadata.page_number == 3
    assert chunks[0].metadata.section == "Section A"
    assert chunks[0].metadata.chunk_id


def test_chunker_uses_overlap_between_adjacent_chunks() -> None:
    text = " ".join(f"token{i}" for i in range(80))
    doc = RawDocument(document_id="doc2", filename="notes.txt", text=text)

    chunks = DocumentChunker(ChunkingConfig(chunk_size=120, chunk_overlap=30)).chunk([doc])

    assert len(chunks) > 1
    first_tail = chunks[0].text.split()[-3:]
    second_text = chunks[1].text
    assert any(token in second_text for token in first_tail)
