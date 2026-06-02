from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    app_name: str = "Production RAG Assistant"
    environment: str = os.getenv("APP_ENV", "development")
    google_api_key: str | None = os.getenv("GOOGLE_API_KEY")
    vector_store: str = os.getenv("VECTOR_STORE", "memory")
    chroma_path: Path = Path(os.getenv("CHROMA_PATH", "storage/chroma"))
    sqlite_path: Path = Path(os.getenv("SQLITE_PATH", "storage/rag_assistant.db"))
    upload_dir: Path = Path(os.getenv("UPLOAD_DIR", "storage/uploads"))
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "25"))
    cors_origins: tuple[str, ...] = tuple(
        origin.strip()
        for origin in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",")
        if origin.strip()
    )
    rate_limit_per_minute: int = int(os.getenv("RATE_LIMIT_PER_MINUTE", "60"))
    retrieval_top_k: int = int(os.getenv("RETRIEVAL_TOP_K", "8"))
    similarity_threshold: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.18"))
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
    embedding_model: str = os.getenv("GEMINI_EMBEDDING_MODEL", "models/text-embedding-004")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    settings.chroma_path.mkdir(parents=True, exist_ok=True)
    settings.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    return settings
