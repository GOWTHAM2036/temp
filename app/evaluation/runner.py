from __future__ import annotations

from dataclasses import dataclass

from app.evaluation.metrics import (
    answer_relevance,
    context_relevance,
    faithfulness,
    hallucination_rate,
    reciprocal_rank,
    retrieval_precision,
    retrieval_recall,
)
from app.evaluation.reports import EvaluationReport


@dataclass(frozen=True)
class EvaluationExample:
    query: str
    answer: str
    retrieved_ids: list[str]
    relevant_ids: set[str]
    contexts: list[str]


class EvaluationRunner:
    def run(self, name: str, examples: list[EvaluationExample], k: int = 5) -> EvaluationReport:
        if not examples:
            raise ValueError("at least one evaluation example is required")
        metric_rows: list[dict[str, float]] = []
        for example in examples:
            metric_rows.append(
                {
                    "retrieval_precision": retrieval_precision(
                        example.retrieved_ids,
                        example.relevant_ids,
                        k,
                    ),
                    "retrieval_recall": retrieval_recall(
                        example.retrieved_ids,
                        example.relevant_ids,
                        k,
                    ),
                    "mrr": reciprocal_rank(example.retrieved_ids, example.relevant_ids),
                    "context_relevance": context_relevance(example.query, example.contexts),
                    "answer_relevance": answer_relevance(example.query, example.answer),
                    "faithfulness": faithfulness(example.answer, example.contexts),
                    "hallucination_rate": hallucination_rate(example.answer, example.contexts),
                }
            )
        metrics = {
            metric: sum(row[metric] for row in metric_rows) / len(metric_rows)
            for metric in metric_rows[0]
        }
        return EvaluationReport(
            name=name,
            metrics={key: round(value, 4) for key, value in metrics.items()},
            examples=[
                {
                    "query": example.query,
                    "retrieved_ids": example.retrieved_ids,
                    "relevant_ids": sorted(example.relevant_ids),
                }
                for example in examples
            ],
        )
