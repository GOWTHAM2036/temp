from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class UsageMetrics:
    requests: int = 0
    total_latency_ms: float = 0.0
    token_estimates: int = 0
    estimated_cost_usd: float = 0.0
    retrieval_events: list[dict[str, object]] = field(default_factory=list)

    def record_request(self, latency_ms: float, token_estimate: int = 0, cost_usd: float = 0.0) -> None:
        self.requests += 1
        self.total_latency_ms += latency_ms
        self.token_estimates += token_estimate
        self.estimated_cost_usd += cost_usd

    def record_retrieval(self, query: str, chunk_ids: list[str], scores: list[float]) -> None:
        self.retrieval_events.append({"query": query, "chunk_ids": chunk_ids, "scores": scores})

    @property
    def average_latency_ms(self) -> float:
        if self.requests == 0:
            return 0.0
        return self.total_latency_ms / self.requests
