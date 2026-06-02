# Production RAG Assistant Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a full-stack production-style RAG assistant with ingestion, retrieval, memory, LangGraph orchestration, evaluation, observability, frontend UX, tests, and deployment assets.

**Architecture:** FastAPI exposes validated upload, chat, search, documents, delete, and health endpoints. A modular RAG core handles document processing, vector indexing, retrieval composition, grounded generation, and citation validation. Next.js provides the operator-facing chat, upload, search, source panel, and history interface.

**Tech Stack:** Python 3.12, FastAPI, Pydantic, LangChain, LangGraph, Google Gemini, ChromaDB-compatible vector interface, SQLite, Next.js, React, TypeScript, Docker.

---

### Task 1: Project Skeleton And Contracts

**Files:**
- Create: `pyproject.toml`
- Create: `app/models/schemas.py`
- Create: `app/config.py`
- Create: `app/main.py`
- Create: `tests/test_contracts.py`

- [ ] **Step 1: Write failing tests**

```python
from app.models.schemas import ChatRequest, SourceCitation


def test_chat_request_requires_non_empty_message() -> None:
    try:
        ChatRequest(message="   ")
    except ValueError as exc:
        assert "message" in str(exc).lower()
    else:
        raise AssertionError("blank message was accepted")


def test_source_citation_normalizes_score() -> None:
    citation = SourceCitation(source_id="c1", filename="a.pdf", score=1.7, excerpt="hello")
    assert citation.score == 1.0
```

- [ ] **Step 2: Run red test**

Run: `python -m pytest tests/test_contracts.py -q`
Expected: import failure because `app.models.schemas` is not implemented.

- [ ] **Step 3: Implement contracts and settings**

Create strongly typed Pydantic models, environment settings, and FastAPI app wiring.

- [ ] **Step 4: Run green test**

Run: `python -m pytest tests/test_contracts.py -q`
Expected: tests pass.

### Task 2: Document Processing

**Files:**
- Create: `app/rag/document_loaders.py`
- Create: `app/rag/text_cleaning.py`
- Create: `app/rag/chunking.py`
- Test: `tests/test_chunking.py`

- [ ] **Step 1: Write failing tests**

```python
from app.rag.chunking import ChunkingConfig, DocumentChunker
from app.models.schemas import RawDocument


def test_chunker_preserves_required_metadata() -> None:
    doc = RawDocument(
        document_id="doc1",
        filename="guide.txt",
        title="Guide",
        text="Intro\n\nSection A\nLangGraph retrieval is useful. " * 30,
        metadata={"page_number": 3, "section": "Section A"},
    )
    chunks = DocumentChunker(ChunkingConfig(chunk_size=180, chunk_overlap=40)).chunk([doc])
    assert chunks
    assert chunks[0].metadata.filename == "guide.txt"
    assert chunks[0].metadata.page_number == 3
    assert chunks[0].metadata.section == "Section A"
    assert chunks[0].metadata.chunk_id
```

- [ ] **Step 2: Run red test**

Run: `python -m pytest tests/test_chunking.py -q`
Expected: import failure.

- [ ] **Step 3: Implement loaders, cleaning, recursive chunking, semantic boundary refinement, and metadata enrichment**

- [ ] **Step 4: Run green test**

Run: `python -m pytest tests/test_chunking.py -q`
Expected: tests pass.

### Task 3: Vector Store And Retrieval

**Files:**
- Create: `app/embeddings/providers.py`
- Create: `app/retrievers/vector_store.py`
- Create: `app/retrievers/ensemble.py`
- Create: `app/retrievers/reranking.py`
- Create: `app/retrievers/compression.py`
- Create: `app/retrievers/validation.py`
- Test: `tests/test_retrieval.py`

- [ ] **Step 1: Write failing tests**

```python
from app.embeddings.providers import HashEmbeddingProvider
from app.models.schemas import Chunk, ChunkMetadata
from app.retrievers.ensemble import EnsembleRetriever
from app.retrievers.vector_store import InMemoryVectorStore


def test_ensemble_retriever_prioritizes_relevant_chunks() -> None:
    embedder = HashEmbeddingProvider(dimensions=64)
    store = InMemoryVectorStore(embedder)
    chunks = [
        Chunk(text="Gemini generates grounded answers from context.", metadata=ChunkMetadata(document_id="d1", chunk_id="c1", filename="ai.txt")),
        Chunk(text="Railway deployment uses containers.", metadata=ChunkMetadata(document_id="d2", chunk_id="c2", filename="deploy.txt")),
    ]
    store.add(chunks)
    result = EnsembleRetriever(store).retrieve("How are grounded answers generated?", top_k=1)
    assert result[0].chunk.metadata.chunk_id == "c1"
    assert result[0].score > 0
```

- [ ] **Step 2: Run red test**

Run: `python -m pytest tests/test_retrieval.py -q`
Expected: import failure.

- [ ] **Step 3: Implement hash and Gemini embedding providers, in-memory and Chroma-compatible vector stores, hybrid retrieval, reranking, compression, and validation**

- [ ] **Step 4: Run green test**

Run: `python -m pytest tests/test_retrieval.py -q`
Expected: tests pass.

### Task 4: Memory, Agents, And Services

**Files:**
- Create: `app/memory/store.py`
- Create: `app/agents/graph.py`
- Create: `app/services/chat_service.py`
- Create: `app/services/document_service.py`
- Create: `app/services/search_service.py`
- Test: `tests/test_memory_and_generation.py`

- [ ] **Step 1: Write failing tests**

```python
from app.memory.store import ConversationMemory


def test_memory_rolls_old_turns_into_summary() -> None:
    memory = ConversationMemory(max_recent_turns=2)
    memory.add_turn("s1", "user", "first")
    memory.add_turn("s1", "assistant", "second")
    memory.add_turn("s1", "user", "third")
    context = memory.context("s1")
    assert "first" in context.summary
    assert [turn.content for turn in context.recent_turns] == ["second", "third"]
```

- [ ] **Step 2: Run red test**

Run: `python -m pytest tests/test_memory_and_generation.py -q`
Expected: import failure.

- [ ] **Step 3: Implement memory and graph nodes for query rewriting, retrieval, validation, answer generation, and citation validation**

- [ ] **Step 4: Run green test**

Run: `python -m pytest tests/test_memory_and_generation.py -q`
Expected: tests pass.

### Task 5: Evaluation And Observability

**Files:**
- Create: `app/evaluation/metrics.py`
- Create: `app/evaluation/reports.py`
- Create: `app/monitoring/logging.py`
- Create: `app/monitoring/metrics.py`
- Test: `tests/test_evaluation.py`

- [ ] **Step 1: Write failing tests**

```python
from app.evaluation.metrics import retrieval_precision, reciprocal_rank


def test_retrieval_metrics_are_computed_from_expected_ids() -> None:
    retrieved = ["c3", "c1", "c2"]
    relevant = {"c1", "c2"}
    assert retrieval_precision(retrieved, relevant, k=2) == 0.5
    assert reciprocal_rank(retrieved, relevant) == 0.5
```

- [ ] **Step 2: Run red test**

Run: `python -m pytest tests/test_evaluation.py -q`
Expected: import failure.

- [ ] **Step 3: Implement metrics, reports, trace logging, latency tracking, token estimates, and cost records**

- [ ] **Step 4: Run green test**

Run: `python -m pytest tests/test_evaluation.py -q`
Expected: tests pass.

### Task 6: API, Frontend, Deployment, And Docs

**Files:**
- Create: `app/api/routes.py`
- Create: `frontend/app/page.tsx`
- Create: `frontend/app/layout.tsx`
- Create: `frontend/app/globals.css`
- Create: `Dockerfile`
- Create: `frontend/Dockerfile`
- Create: `docker-compose.yml`
- Create: `k8s/api.yaml`
- Create: `k8s/frontend.yaml`
- Create: `docs/api.md`
- Create: `docs/deployment.md`
- Create: `docs/testing.md`
- Create: `docs/performance-benchmarks.md`
- Create: `README.md`

- [ ] **Step 1: Implement API routes and frontend workbench**

Expose `/upload`, `/chat`, `/search`, `/documents`, `/documents/{document_id}`, and `/health`.

- [ ] **Step 2: Add deployment and documentation**

Include Docker Compose, Kubernetes manifests, Render, Railway, API, testing, and benchmark docs.

- [ ] **Step 3: Run verification**

Run: `python -m pytest -q`
Expected: all available tests pass.
