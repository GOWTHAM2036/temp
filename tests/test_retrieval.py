from app.embeddings.providers import HashEmbeddingProvider
from app.models.schemas import Chunk, ChunkMetadata
from app.retrievers.ensemble import EnsembleRetriever
from app.retrievers.validation import RetrievalValidator
from app.retrievers.vector_store import InMemoryVectorStore


def test_ensemble_retriever_prioritizes_relevant_chunks() -> None:
    embedder = HashEmbeddingProvider(dimensions=64)
    store = InMemoryVectorStore(embedder)
    chunks = [
        Chunk(
            text="Gemini generates grounded answers from context.",
            metadata=ChunkMetadata(document_id="d1", chunk_id="c1", filename="ai.txt"),
        ),
        Chunk(
            text="Railway deployment uses containers.",
            metadata=ChunkMetadata(document_id="d2", chunk_id="c2", filename="deploy.txt"),
        ),
    ]
    store.add(chunks)

    result = EnsembleRetriever(store).retrieve("How are grounded answers generated?", top_k=1)

    assert result[0].chunk.metadata.chunk_id == "c1"
    assert result[0].score > 0


def test_retrieval_validator_rejects_weak_evidence() -> None:
    validator = RetrievalValidator(min_score=0.6, min_results=1)

    assert not validator.is_valid([])
