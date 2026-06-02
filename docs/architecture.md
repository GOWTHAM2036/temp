# Architecture Diagrams

## System Context

```mermaid
flowchart TB
  User["User"] --> Frontend["Next.js Workbench"]
  Frontend --> API["FastAPI Backend"]
  API --> Gemini["Google Gemini API"]
  API --> Vector["ChromaDB or In-Memory Vector Store"]
  API --> SQLite["SQLite Metadata and Metrics"]
  API --> Reports["Evaluation Reports and Dashboards"]
```

## Agent Graph

```mermaid
stateDiagram-v2
  [*] --> RewriteQuery
  RewriteQuery --> Retrieve
  Retrieve --> Compress
  Compress --> ValidateRetrieval
  ValidateRetrieval --> GenerateAnswer: evidence sufficient
  ValidateRetrieval --> Fallback: evidence weak
  GenerateAnswer --> ValidateCitations
  Fallback --> ValidateCitations
  ValidateCitations --> PersistMemory
  PersistMemory --> [*]
```

## Retrieval Stack

```mermaid
flowchart LR
  Query["Question"] --> Multi["Multi-query rewrite"]
  Multi --> Dense["Dense retrieval"]
  Multi --> Lexical["Lexical scoring"]
  Dense --> Ensemble["Score ensemble"]
  Lexical --> Ensemble
  Ensemble --> Rerank["Cross-encoder or token rerank"]
  Rerank --> Compress["Context compressor"]
  Compress --> Verify["Threshold validation"]
```
