# Production RAG Assistant Design

## Goal

Build a document-aware AI assistant that ingests unstructured and structured sources, retrieves grounded evidence, answers with source citations, tracks quality metrics, and exposes a polished chat and search interface.

## Recommended Approach

Use a FastAPI backend with a modular RAG core and a Next.js frontend. The backend owns ingestion, chunking, retrieval, memory, LangGraph orchestration, evaluation, and monitoring. The frontend owns streaming chat, uploads, semantic search, source inspection, and conversation history.

This approach is preferable to a monolithic notebook or single Python script because each capability can be tested independently, deployed in containers, and extended to larger document collections.

## Alternative Approaches Considered

1. LlamaIndex-only application: faster to build but less explicit control over retrieval composition, verification, and graph routing.
2. Managed vector database-first architecture: stronger scaling story but adds operational dependencies that are unnecessary for a college competition demo.
3. Local-first modular architecture with Chroma and Gemini adapters: best balance of production shape, offline tests, and deployability.

## Backend Architecture

The backend is split into bounded modules:

- `app/api`: FastAPI routers and request validation.
- `app/config.py`: environment-driven settings.
- `app/database`: SQLite metadata store and repositories.
- `app/rag`: document loading, cleaning, chunking, ingestion, answer policies.
- `app/embeddings`: embedding providers for Gemini and deterministic local testing.
- `app/retrievers`: dense, hybrid, multi-query, parent-child, compression, ensemble, reranking, and validation.
- `app/agents`: LangGraph workflow with query rewrite, retrieval, verification, generation, and citation validation nodes.
- `app/memory`: session, summary, and long-term memory.
- `app/evaluation`: retrieval and answer-quality metrics plus report generation.
- `app/monitoring`: structured logging, request tracing, latency, token, and cost metrics.
- `app/services`: application services used by API routers.
- `app/models`: Pydantic request and response contracts.

The system uses ChromaDB for vector storage in production mode. A deterministic in-process vector store is included for tests and local demos without external API keys.

## Data Flow

```mermaid
flowchart LR
  U["User Upload"] --> API["FastAPI /upload"]
  API --> Load["Document Loader"]
  Load --> Clean["Cleaner"]
  Clean --> Chunk["Recursive + Semantic Chunker"]
  Chunk --> Meta["Metadata Enrichment"]
  Meta --> Embed["Embedding Provider"]
  Embed --> Vector["Vector Store"]
  Meta --> SQL["SQLite Metadata DB"]

  Q["User Query"] --> Chat["FastAPI /chat"]
  Chat --> Rewrite["Query Rewrite Agent"]
  Rewrite --> Retrieve["Ensemble Retrieval"]
  Retrieve --> Rerank["Cross-Encoder Rerank"]
  Rerank --> Compress["Context Compression"]
  Compress --> Verify["Retrieval Validation"]
  Verify --> Generate["Grounded Gemini Generation"]
  Generate --> Cite["Citation Validation"]
  Cite --> Stream["Streaming Response"]
```

## Retrieval Design

Retrieval combines:

- Dense semantic retrieval over embeddings.
- Hybrid lexical and semantic search.
- Multi-query expansion for ambiguous questions.
- Parent-child retrieval so answers can cite precise chunks while using broader parent context.
- Similarity thresholds to avoid weak evidence.
- Cross-encoder reranking when `sentence-transformers` is available.
- Context compression to reduce prompt size while preserving evidence.
- Ensemble scoring that normalizes dense, lexical, and parent-child signals.

## Hallucination Control

Answers are generated only from verified retrieved context. The answer policy enforces:

- Fallback response when evidence is insufficient.
- Inline citations tied to source IDs.
- Citation validation that removes unsupported claims.
- Confidence score based on retrieval strength, reranker scores, and citation coverage.
- Structured response fields for answer, citations, confidence, and warnings.

## Memory Design

Memory is layered:

- Session memory stores recent turns per conversation.
- Summary memory compresses older turns.
- Long-term memory stores reusable user preferences and stable facts in SQLite.
- Context window optimization chooses the smallest set of recent turns, summaries, and retrieved documents needed for generation.

## Evaluation Design

The evaluation package computes:

- Retrieval precision, recall, and MRR from labeled expected chunk IDs.
- Context relevance from query-context embedding similarity.
- Answer relevance from query-answer similarity.
- Faithfulness from citation coverage and claim support.
- Hallucination rate from unsupported answer sentences.

Reports are emitted as JSON and Markdown with latency, token usage, and retrieval diagnostics.

## Observability Design

Every request receives a trace ID. Structured logs include endpoint, latency, retrieved chunk IDs, scores, token estimates, and cost estimates. Metrics are stored in SQLite for local dashboards and can be exported to external systems later.

## Frontend Design

The frontend is a Next.js app with:

- A split workbench layout for chat and evidence.
- Streaming assistant responses.
- Drag-and-drop file upload.
- Semantic search panel.
- Conversation list and active session state.
- Citation cards showing filename, page, section, score, and excerpt.

The UI is a productivity tool, not a landing page.

## Security Design

Security controls include:

- Strict Pydantic validation.
- Upload extension and size checks.
- Path normalization to prevent traversal.
- Rate limiting middleware.
- Secrets loaded only from environment variables.
- CORS allowlist.
- Sanitized document text before embedding or prompting.

## Deployment Design

Deployment assets include:

- Backend Dockerfile.
- Frontend Dockerfile.
- Docker Compose for local full-stack deployment.
- Render and Railway deployment guides.
- Kubernetes manifests for API, frontend, persistent volumes, and services.

## Scope Decision

The implementation is complete enough to run locally, pass core tests, and demonstrate advanced RAG architecture. Cloud services require environment variables for Gemini and optional production reranking models.
