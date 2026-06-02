from __future__ import annotations

from app.models.schemas import RetrievalResult


class RetrievalValidator:
    def __init__(self, min_score: float = 0.18, min_results: int = 1) -> None:
        self.min_score = min_score
        self.min_results = min_results

    def is_valid(self, results: list[RetrievalResult]) -> bool:
        strong = [result for result in results if result.score >= self.min_score]
        return len(strong) >= self.min_results

    def filter(self, results: list[RetrievalResult]) -> list[RetrievalResult]:
        return [result for result in results if result.score >= self.min_score]
