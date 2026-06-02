# Database Schema

The default local persistence layer is SQLite. Vector embeddings are stored in ChromaDB when `VECTOR_STORE=chroma`, or in the in-process vector store for tests and demos.

## `documents`

| Column | Type | Description |
|---|---|---|
| `document_id` | `TEXT PRIMARY KEY` | Stable ID assigned during ingestion. |
| `filename` | `TEXT NOT NULL` | Original uploaded filename or URL. |
| `title` | `TEXT` | Document title or derived stem. |
| `source_type` | `TEXT NOT NULL` | `pdf`, `docx`, `txt`, `web`, `csv`, `json`, or `markdown`. |
| `chunk_count` | `INTEGER NOT NULL` | Number of indexed chunks. |
| `created_at` | `TEXT NOT NULL` | ISO timestamp. |

## `request_metrics`

| Column | Type | Description |
|---|---|---|
| `trace_id` | `TEXT PRIMARY KEY` | Request trace identifier. |
| `endpoint` | `TEXT NOT NULL` | API endpoint name. |
| `latency_ms` | `REAL NOT NULL` | Request latency. |
| `token_estimate` | `INTEGER NOT NULL` | Estimated prompt and response token count. |
| `created_at` | `TEXT` | SQLite timestamp. |

## Vector Metadata

Every vector record stores:

- `document_id`
- `chunk_id`
- `filename`
- `page_number`
- `section`
- `title`
- `parent_id`
- `source_type`
- `timestamp`
- `start_char`
- `end_char`
