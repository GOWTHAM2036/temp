# API Documentation

Base URL: `http://localhost:8000`

## `GET /health`

Returns service readiness.

```json
{
  "status": "ok",
  "service": "Production RAG Assistant",
  "version": "0.1.0"
}
```

## `POST /upload`

Uploads and indexes one document. Supported extensions: PDF, DOCX, TXT, Markdown, CSV, JSON.

Request: multipart form with `file`.

Response:

```json
{
  "document_id": "5f1...",
  "filename": "paper.pdf",
  "chunks_indexed": 42,
  "trace_id": "b1e..."
}
```

## `POST /chat`

Runs the agentic RAG workflow.

Request:

```json
{
  "message": "What does the document say about evaluation?",
  "session_id": "demo-session",
  "top_k": 8,
  "stream": false
}
```

Response:

```json
{
  "answer": "Evaluation uses precision, recall, MRR, faithfulness, and hallucination rate. [1]",
  "citations": [
    {
      "source_id": "doc:chunk:0:abc",
      "filename": "report.pdf",
      "score": 0.91,
      "excerpt": "Evaluation uses precision, recall...",
      "page_number": 4,
      "section": "Evaluation"
    }
  ],
  "confidence": 0.87,
  "trace_id": "9a1...",
  "warnings": []
}
```

## `POST /search`

Runs semantic search without answer generation.

Request:

```json
{
  "query": "retrieval evaluation",
  "top_k": 8
}
```

## `GET /documents`

Lists indexed documents.

## `DELETE /documents?document_id=<id>`

Deletes one indexed document and its vector records.

## `DELETE /documents/{document_id}`

Path-parameter variant of document deletion.

## Error Handling

- `400`: invalid upload, unsupported file type, or oversized file.
- `422`: request validation failure.
- `429`: rate limit exceeded.
- `404`: document not found.
