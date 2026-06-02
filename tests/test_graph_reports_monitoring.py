from __future__ import annotations

import asyncio

from app.agents.graph import RAGGraph
from app.embeddings.providers import HashEmbeddingProvider
from app.evaluation.reports import EvaluationReport, ReportWriter
from app.evaluation.runner import EvaluationExample, EvaluationRunner
from app.memory.store import ConversationMemory
from app.models.schemas import Chunk, ChunkMetadata
from app.monitoring.dashboard import DashboardWriter
from app.monitoring.logging import new_trace_id, traced
from app.monitoring.metrics import UsageMetrics
from app.rag.answering import GroundedAnswerPolicy
from app.retrievers.compression import ContextCompressor
from app.retrievers.ensemble import EnsembleRetriever
from app.retrievers.validation import RetrievalValidator
from app.retrievers.vector_store import InMemoryVectorStore


def test_graph_returns_fallback_when_retrieval_is_empty() -> None:
    store = InMemoryVectorStore(HashEmbeddingProvider())
    graph = RAGGraph(
        retriever=EnsembleRetriever(store),
        memory=ConversationMemory(),
        validator=RetrievalValidator(min_score=0.9),
        compressor=ContextCompressor(),
        answer_policy=GroundedAnswerPolicy(),
    )

    response = asyncio.run(graph.run("Unknown?", "s1", "trace", top_k=3))

    assert response.confidence == 0.0
    assert response.warnings == ["insufficient_retrieval_evidence"]


def test_report_writer_outputs_json_and_markdown(tmp_path) -> None:
    report = EvaluationReport(
        name="Demo Report",
        metrics={"precision": 1.0, "recall": 0.5},
        examples=[{"query": "q"}],
    )

    json_path, md_path = ReportWriter(tmp_path).write(report)

    assert "precision" in json_path.read_text(encoding="utf-8")
    assert "| precision | 1.0000 |" in md_path.read_text(encoding="utf-8")


def test_evaluation_runner_averages_metrics() -> None:
    report = EvaluationRunner().run(
        "Eval",
        [
            EvaluationExample(
                query="Gemini retrieval",
                answer="Gemini retrieval is grounded.",
                retrieved_ids=["c1", "c2"],
                relevant_ids={"c1"},
                contexts=["Gemini retrieval is grounded."],
            )
        ],
        k=2,
    )

    assert report.metrics["retrieval_precision"] == 0.5
    assert report.metrics["faithfulness"] == 1.0


def test_usage_dashboard_records_metrics(tmp_path) -> None:
    metrics = UsageMetrics()
    metrics.record_request(latency_ms=25.0, token_estimate=100, cost_usd=0.001)
    metrics.record_retrieval("query", ["c1"], [0.8])

    path = DashboardWriter(tmp_path).write_usage_dashboard(metrics)

    payload = path.read_text(encoding="utf-8")
    assert '"requests": 1' in payload
    assert "retrieval_events" in payload


def test_trace_context_logs_without_error() -> None:
    trace_id = new_trace_id()

    with traced("unit_test_event", trace_id, component="test"):
        pass

    assert len(trace_id) == 32


def test_vector_store_delete_document() -> None:
    store = InMemoryVectorStore(HashEmbeddingProvider())
    store.add(
        [
            Chunk(
                text="Alpha beta",
                metadata=ChunkMetadata(document_id="d1", chunk_id="c1", filename="a.txt"),
            )
        ]
    )

    assert store.delete_document("d1") == 1
    assert store.search("Alpha", top_k=1) == []
