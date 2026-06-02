from __future__ import annotations

import re

from app.rag.text_cleaning import tokens


def retrieval_precision(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    selected = retrieved_ids[:k]
    if not selected:
        return 0.0
    return len(set(selected) & relevant_ids) / len(selected)


def retrieval_recall(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    return len(set(retrieved_ids[:k]) & relevant_ids) / len(relevant_ids)


def reciprocal_rank(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    for index, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant_ids:
            return 1.0 / index
    return 0.0


def context_relevance(query: str, contexts: list[str]) -> float:
    query_terms = tokens(query)
    if not query_terms or not contexts:
        return 0.0
    scores = [len(query_terms & tokens(context)) / len(query_terms) for context in contexts]
    return round(sum(scores) / len(scores), 4)


def answer_relevance(query: str, answer: str) -> float:
    query_terms = tokens(query)
    if not query_terms:
        return 0.0
    return round(len(query_terms & tokens(answer)) / len(query_terms), 4)


def hallucination_rate(answer: str, contexts: list[str]) -> float:
    sentences = [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", answer) if sentence.strip()]
    if not sentences:
        return 0.0
    context_terms = tokens(" ".join(contexts))
    unsupported = 0
    for sentence in sentences:
        sentence_terms = tokens(sentence)
        if sentence_terms and len(sentence_terms & context_terms) / len(sentence_terms) < 0.5:
            unsupported += 1
    return unsupported / len(sentences)


def faithfulness(answer: str, contexts: list[str]) -> float:
    return round(1.0 - hallucination_rate(answer, contexts), 4)
