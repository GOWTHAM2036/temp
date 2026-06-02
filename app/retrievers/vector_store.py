from __future__ import annotations

import math
from dataclasses import dataclass

from app.embeddings.providers import EmbeddingProvider
from app.models.schemas import Chunk


@dataclass(frozen=True)
class VectorMatch:
    chunk: Chunk
    score: float


def cosine_similarity(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left)) or 1.0
    right_norm = math.sqrt(sum(b * b for b in right)) or 1.0
    return max(0.0, min(1.0, (dot / (left_norm * right_norm) + 1.0) / 2.0))


class InMemoryVectorStore:
    def __init__(self, embedding_provider: EmbeddingProvider) -> None:
        self.embedding_provider = embedding_provider
        self._records: dict[str, tuple[Chunk, list[float]]] = {}

    def add(self, chunks: list[Chunk]) -> None:
        vectors = self.embedding_provider.embed_documents([chunk.text for chunk in chunks])
        for chunk, vector in zip(chunks, vectors):
            self._records[chunk.metadata.chunk_id] = (chunk, vector)

    def search(self, query: str, top_k: int = 8) -> list[VectorMatch]:
        query_vector = self.embedding_provider.embed_query(query)
        matches = [
            VectorMatch(chunk=chunk, score=cosine_similarity(query_vector, vector))
            for chunk, vector in self._records.values()
        ]
        matches.sort(key=lambda match: match.score, reverse=True)
        return matches[:top_k]

    def delete_document(self, document_id: str) -> int:
        delete_ids = [
            chunk_id
            for chunk_id, (chunk, _) in self._records.items()
            if chunk.metadata.document_id == document_id
        ]
        for chunk_id in delete_ids:
            del self._records[chunk_id]
        return len(delete_ids)

    def list_chunks(self) -> list[Chunk]:
        return [chunk for chunk, _ in self._records.values()]


class ChromaVectorStore:
    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        persist_directory: str,
        collection_name: str = "documents",
    ) -> None:
        self.embedding_provider = embedding_provider
        try:
            import chromadb
        except ImportError as exc:
            raise RuntimeError("Chroma vector store requires chromadb") from exc
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_or_create_collection(collection_name)

    def add(self, chunks: list[Chunk]) -> None:
        embeddings = self.embedding_provider.embed_documents([chunk.text for chunk in chunks])
        self.collection.upsert(
            ids=[chunk.metadata.chunk_id for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            embeddings=embeddings,
            metadatas=[chunk.metadata.model_dump(mode="json") for chunk in chunks],
        )

    def search(self, query: str, top_k: int = 8) -> list[VectorMatch]:
        result = self.collection.query(
            query_embeddings=[self.embedding_provider.embed_query(query)],
            n_results=top_k,
        )
        matches: list[VectorMatch] = []
        ids = result.get("ids", [[]])[0]
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]
        from app.models.schemas import ChunkMetadata

        for chunk_id, text, metadata, distance in zip(ids, documents, metadatas, distances):
            metadata = dict(metadata)
            metadata["chunk_id"] = metadata.get("chunk_id") or chunk_id
            matches.append(
                VectorMatch(
                    chunk=Chunk(text=text, metadata=ChunkMetadata(**metadata)),
                    score=max(0.0, min(1.0, 1.0 - float(distance))),
                )
            )
        return matches

    def delete_document(self, document_id: str) -> int:
        result = self.collection.get(where={"document_id": document_id})
        ids = result.get("ids", [])
        if ids:
            self.collection.delete(ids=ids)
        return len(ids)
