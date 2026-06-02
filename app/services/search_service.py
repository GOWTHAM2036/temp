from __future__ import annotations

from app.models.schemas import SearchResponse, SourceCitation
from app.retrievers.compression import ContextCompressor
from app.retrievers.ensemble import EnsembleRetriever
from app.retrievers.validation import RetrievalValidator


class SearchService:
    def __init__(
        self,
        retriever: EnsembleRetriever,
        validator: RetrievalValidator,
        compressor: ContextCompressor,
    ) -> None:
        self.retriever = retriever
        self.validator = validator
        self.compressor = compressor

    def search(self, query: str, top_k: int, trace_id: str) -> SearchResponse:
        results = self.retriever.retrieve(query, top_k=top_k)
        filtered = self.validator.filter(self.compressor.compress(query, results))
        citations = [
            SourceCitation(
                source_id=result.chunk.metadata.chunk_id,
                filename=result.chunk.metadata.filename,
                page_number=result.chunk.metadata.page_number,
                section=result.chunk.metadata.section,
                title=result.chunk.metadata.title,
                score=result.score,
                excerpt=result.chunk.text[:360],
            )
            for result in filtered
        ]
        return SearchResponse(query=query, results=citations, trace_id=trace_id)
