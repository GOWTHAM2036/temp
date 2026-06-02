from __future__ import annotations

from app.models.schemas import RetrievalResult
from app.rag.text_cleaning import sentence_split, tokens


class ContextCompressor:
    def __init__(self, max_chars_per_chunk: int = 700) -> None:
        self.max_chars_per_chunk = max_chars_per_chunk

    def compress(self, query: str, results: list[RetrievalResult]) -> list[RetrievalResult]:
        query_terms = tokens(query)
        compressed: list[RetrievalResult] = []
        for result in results:
            sentences = sentence_split(result.chunk.text)
            ranked = sorted(
                sentences,
                key=lambda sentence: len(tokens(sentence) & query_terms),
                reverse=True,
            )
            text = " ".join(ranked[:4]).strip() or result.chunk.text
            result.chunk.text = text[: self.max_chars_per_chunk]
            result.debug["compressed"] = True
            compressed.append(result)
        return compressed
