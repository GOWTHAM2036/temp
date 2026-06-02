# Testing Guide

## Test Types

- Unit tests: schemas, chunking, embeddings, retrieval, memory, evaluation.
- API tests: FastAPI health and validation.
- Retrieval tests: ranking, threshold filtering, and deterministic embeddings.
- Integration tests: upload followed by chat/search can be added with fixture documents.
- End-to-end tests: run frontend and backend, upload a document, ask a grounded question, inspect citations.

## Commands

```bash
python -m pytest -q
python -m pytest --cov=app --cov-report=term-missing
```

## Coverage Target

The target is over 90 percent for backend modules. External service adapters are intentionally thin and should be covered with integration tests in an environment with Gemini and Chroma enabled.

## Red-Green Workflow

Tests in `tests/` were written before production modules. They assert:

- Blank chat messages are rejected.
- Citation scores are normalized.
- Chunks preserve metadata.
- Retrieval prioritizes relevant chunks.
- Weak retrieval evidence is rejected.
- Memory summarizes older turns.
- Hallucination metrics detect unsupported sentences.
- API health and validation contracts hold.
