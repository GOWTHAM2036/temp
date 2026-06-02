from app.evaluation.metrics import (
    hallucination_rate,
    reciprocal_rank,
    retrieval_precision,
    retrieval_recall,
)


def test_retrieval_metrics_are_computed_from_expected_ids() -> None:
    retrieved = ["c3", "c1", "c2"]
    relevant = {"c1", "c2"}

    assert retrieval_precision(retrieved, relevant, k=2) == 0.5
    assert retrieval_recall(retrieved, relevant, k=3) == 1.0
    assert reciprocal_rank(retrieved, relevant) == 0.5


def test_hallucination_rate_counts_unsupported_sentences() -> None:
    answer = "Gemini is used. Unsupported claim appears."
    contexts = ["Gemini is used for grounded generation."]

    assert hallucination_rate(answer, contexts) == 0.5
