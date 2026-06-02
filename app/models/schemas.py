from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class RawDocument(BaseModel):
    document_id: str
    filename: str
    text: str
    title: str | None = None
    source_type: Literal["pdf", "docx", "txt", "web", "csv", "json", "markdown", "unknown"] = "unknown"
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)

    @field_validator("document_id", "filename", "text")
    @classmethod
    def require_text(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("value must not be blank")
        return value.strip()


class ChunkMetadata(BaseModel):
    document_id: str
    chunk_id: str
    filename: str
    page_number: int | None = None
    section: str | None = None
    title: str | None = None
    parent_id: str | None = None
    source_type: str = "unknown"
    timestamp: datetime = Field(default_factory=utc_now)
    start_char: int = 0
    end_char: int = 0

    @field_validator("document_id", "chunk_id", "filename")
    @classmethod
    def require_identifier(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("identifier fields must not be blank")
        return value.strip()


class Chunk(BaseModel):
    text: str
    metadata: ChunkMetadata

    @field_validator("text")
    @classmethod
    def require_chunk_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("chunk text must not be blank")
        return cleaned


class RetrievalResult(BaseModel):
    chunk: Chunk
    score: float = Field(ge=0.0, le=1.0)
    retriever: str
    debug: dict[str, Any] = Field(default_factory=dict)


class SourceCitation(BaseModel):
    source_id: str
    filename: str
    score: float = Field(default=0.0)
    excerpt: str
    page_number: int | None = None
    section: str | None = None
    title: str | None = None

    @field_validator("source_id", "filename", "excerpt")
    @classmethod
    def require_non_empty(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("citation fields must not be blank")
        return value.strip()

    @field_validator("score")
    @classmethod
    def clamp_score(cls, value: float) -> float:
        return max(0.0, min(1.0, value))


class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"
    top_k: int = Field(default=8, ge=1, le=30)
    stream: bool = False

    @field_validator("message", "session_id")
    @classmethod
    def require_non_empty(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("message and session_id must not be blank")
        return value.strip()


class SearchRequest(BaseModel):
    query: str
    top_k: int = Field(default=8, ge=1, le=50)

    @field_validator("query")
    @classmethod
    def require_query(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("query must not be blank")
        return value.strip()


class ChatResponse(BaseModel):
    answer: str
    citations: list[SourceCitation] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    trace_id: str
    warnings: list[str] = Field(default_factory=list)


class SearchResponse(BaseModel):
    query: str
    results: list[SourceCitation]
    trace_id: str


class UploadResponse(BaseModel):
    document_id: str
    filename: str
    chunks_indexed: int
    trace_id: str


class DocumentRecord(BaseModel):
    document_id: str
    filename: str
    title: str | None = None
    source_type: str = "unknown"
    chunk_count: int = 0
    created_at: datetime = Field(default_factory=utc_now)


class HealthResponse(BaseModel):
    status: Literal["ok"]
    service: str
    version: str
