from __future__ import annotations

from app.models.schemas import RetrievalResult
from app.rag.text_cleaning import tokens
from app.retrievers.reranking import TokenOverlapReranker
from app.retrievers.vector_store import InMemoryVectorStore, VectorMatch


class MultiQueryRewriter:
    def rewrite(self, query: str) -> list[str]:
        cleaned = query.strip()
        variants = [cleaned]
        lowered = cleaned.lower()
        if "how " in lowered or "what " in lowered:
            variants.append(lowered.replace("how ", "").replace("what ", "").strip())
        variants.append(" ".join(sorted(tokens(cleaned))))
        return list(dict.fromkeys(variant for variant in variants if variant))


class EnsembleRetriever:
    def __init__(self, vector_store: InMemoryVectorStore, reranker: TokenOverlapReranker | None = None) -> None:
        self.vector_store = vector_store
        self.rewriter = MultiQueryRewriter()
        self.reranker = reranker or TokenOverlapReranker()

    def retrieve(self, query: str, top_k: int = 8) -> list[RetrievalResult]:
        combined: dict[str, RetrievalResult] = {}
        for variant in self.rewriter.rewrite(query):
            for match in self.vector_store.search(variant, top_k=top_k * 2):
                result = self._from_match(query, match)
                chunk_id = result.chunk.metadata.chunk_id
                if chunk_id not in combined or result.score > combined[chunk_id].score:
                    combined[chunk_id] = result
        return self.reranker.rerank(query, list(combined.values()), top_k)

    @staticmethod
    def _from_match(query: str, match: VectorMatch) -> RetrievalResult:
        query_terms = tokens(query)
        chunk_terms = tokens(match.chunk.text)
        lexical = len(query_terms & chunk_terms) / max(1, len(query_terms))
        score = round(min(1.0, (match.score * 0.7) + (lexical * 0.3)), 4)
        return RetrievalResult(
            chunk=match.chunk,
            score=score,
            retriever="ensemble_dense_hybrid",
            debug={"dense_score": match.score, "lexical_score": lexical},
        )
