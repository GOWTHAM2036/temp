# Production RAG Assistant

A full-stack, document-aware AI assistant built for a college-level AI project competition. It demonstrates modern Retrieval-Augmented Generation practices: ingestion, metadata-rich chunking, hybrid retrieval, reranking, context compression, memory, LangGraph-style orchestration, grounded answering, citation validation, evaluation, observability, and deployable infrastructure.

## Features

- Upload PDF, DOCX, TXT, Markdown, CSV, and JSON documents.
- Index metadata-rich chunks with filename, page, section, title, timestamp, parent ID, and chunk ID.
- Retrieve with dense, lexical, multi-query, parent-aware, ensemble-style ranking.
- Compress retrieved context before answer generation.
- Reject weak evidence and return grounded fallback responses.
- Maintain session memory, summary memory, and long-term memory hooks.
- Return source citations with scores and excerpts.
- Compute precision, recall, MRR, relevance, faithfulness, and hallucination rate.
- Track trace IDs, latency, token estimates, retrieval diagnostics, and dashboard artifacts.
- Run a Next.js workbench with chat, uploads, search, source panel, and conversation state.

## Architecture

```text
app/
  api/          FastAPI routes
  services/     Application services
  rag/          Loading, cleaning, chunking, answering
  embeddings/   Gemini and deterministic embedding providers
  retrievers/   Vector store, ensemble retrieval, reranking, compression
  agents/       LangGraph-compatible RAG workflow
  memory/       Conversation and summary memory
  evaluation/   Metrics and reports
  monitoring/   Tracing, logging, metrics, dashboard writer
  database/     SQLite repository
  models/       Pydantic contracts
tests/          Unit and API tests
frontend/       Next.js app
k8s/            Kubernetes manifests
docs/           Architecture, API, deployment, testing, benchmarks
```

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
python -m pytest -q
uvicorn app.main:app --reload
```

In another terminal:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:3000`.

## Configuration

Copy `.env.example` to `.env`. For production retrieval with Chroma and Gemini:

```text
GOOGLE_API_KEY=<your-key>
VECTOR_STORE=chroma
```

Without a Google API key, the backend uses deterministic local embeddings so tests and local demos can run offline.

## API

See [docs/api.md](docs/api.md).

## Deployment

See [docs/deployment.md](docs/deployment.md).

## Testing

```bash
python -m pytest -q
python -m pytest --cov=app --cov-report=term-missing
```

See [docs/testing.md](docs/testing.md).

## Benchmarks

See [docs/performance-benchmarks.md](docs/performance-benchmarks.md).
