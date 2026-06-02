from __future__ import annotations

from app.models.schemas import RetrievalResult
from app.rag.text_cleaning import tokens


class TokenOverlapReranker:
    def rerank(self, query: str, results: list[RetrievalResult], top_k: int) -> list[RetrievalResult]:
        query_terms = tokens(query)
        scored: list[RetrievalResult] = []
        for result in results:
            overlap = len(query_terms & tokens(result.chunk.text))
            lexical = overlap / max(1, len(query_terms))
            result.score = round(min(1.0, (result.score * 0.65) + (lexical * 0.35)), 4)
            result.debug["lexical_overlap"] = overlap
            scored.append(result)
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]


class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError("Cross-encoder reranking requires sentence-transformers") from exc
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, results: list[RetrievalResult], top_k: int) -> list[RetrievalResult]:
        if not results:
            return []
        pairs = [(query, result.chunk.text) for result in results]
        raw_scores = self.model.predict(pairs)
        max_score = max(float(score) for score in raw_scores) or 1.0
        for result, raw_score in zip(results, raw_scores):
            result.score = max(0.0, min(1.0, float(raw_score) / max_score))
            result.debug["cross_encoder_score"] = float(raw_score)
        return sorted(results, key=lambda item: item.score, reverse=True)[:top_k]
