from __future__ import annotations

import shutil
import uuid
from pathlib import Path

from fastapi import UploadFile

from app.config import Settings
from app.database.repository import MetadataRepository
from app.models.schemas import DocumentRecord, UploadResponse
from app.rag.chunking import DocumentChunker
from app.rag.document_loaders import DocumentLoader
from app.rag.text_cleaning import clean_document_text
from app.retrievers.vector_store import InMemoryVectorStore


class DocumentService:
    def __init__(
        self,
        settings: Settings,
        repository: MetadataRepository,
        vector_store: InMemoryVectorStore,
        chunker: DocumentChunker | None = None,
        loader: DocumentLoader | None = None,
    ) -> None:
        self.settings = settings
        self.repository = repository
        self.vector_store = vector_store
        self.chunker = chunker or DocumentChunker()
        self.loader = loader or DocumentLoader()

    async def upload(self, file: UploadFile, trace_id: str) -> UploadResponse:
        filename = self._safe_filename(file.filename or "upload.txt")
        suffix = DocumentLoader.detect_extension(filename, file.content_type)
        if suffix not in self.loader.supported_extensions:
            raise ValueError(f"Unsupported file type: {suffix}")
        data = await file.read()
        max_bytes = self.settings.max_upload_mb * 1024 * 1024
        if len(data) > max_bytes:
            raise ValueError(f"File exceeds {self.settings.max_upload_mb} MB upload limit")
        document_id = uuid.uuid4().hex
        target = self.settings.upload_dir / f"{document_id}{suffix}"
        target.write_bytes(data)
        return self.ingest_local_file(target, trace_id, filename)

    def ingest_local_file(
        self,
        file_path: Path,
        trace_id: str,
        display_name: str | None = None,
    ) -> UploadResponse:
        filename = display_name or self._safe_filename(file_path.name)
        suffix = file_path.suffix.lower()
        if suffix not in self.loader.supported_extensions:
            raise ValueError(f"Unsupported file type: {suffix}")
        document_id = uuid.uuid4().hex
        documents = self.loader.load_path(file_path, document_id=document_id)
        chunks = self.chunker.chunk(documents)
        self.vector_store.add(chunks)
        record = DocumentRecord(
            document_id=document_id,
            filename=filename,
            title=file_path.stem,
            source_type=documents[0].source_type,
            chunk_count=len(chunks),
        )
        self.repository.upsert_document(record)
        return UploadResponse(
            document_id=document_id,
            filename=filename,
            chunks_indexed=len(chunks),
            trace_id=trace_id,
        )

    async def ingest_web_page(self, url: str, trace_id: str) -> UploadResponse:
        try:
            import httpx
            from bs4 import BeautifulSoup
        except ImportError as exc:
            raise RuntimeError("Web ingestion requires httpx and beautifulsoup4") from exc
        async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
            response = await client.get(url)
            response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()
        text = clean_document_text(soup.get_text("\n"))
        document_id = uuid.uuid4().hex
        from app.models.schemas import RawDocument

        raw = RawDocument(
            document_id=document_id,
            filename=url,
            title=soup.title.string.strip() if soup.title and soup.title.string else url,
            text=text,
            source_type="web",
            metadata={"url": url},
        )
        chunks = self.chunker.chunk([raw])
        self.vector_store.add(chunks)
        record = DocumentRecord(
            document_id=document_id,
            filename=url,
            title=raw.title,
            source_type="web",
            chunk_count=len(chunks),
        )
        self.repository.upsert_document(record)
        return UploadResponse(
            document_id=document_id,
            filename=url,
            chunks_indexed=len(chunks),
            trace_id=trace_id,
        )

    def list_documents(self) -> list[DocumentRecord]:
        return self.repository.list_documents()

    def delete_document(self, document_id: str) -> bool:
        removed = self.repository.delete_document(document_id)
        self.vector_store.delete_document(document_id)
        upload_files = self.settings.upload_dir.glob(f"{document_id}.*")
        for path in upload_files:
            if path.is_file():
                path.unlink()
            elif path.is_dir():
                shutil.rmtree(path)
        return removed

    @staticmethod
    def _safe_filename(filename: str) -> str:
        name = Path(filename).name.replace("\x00", "")
        if not name.strip() or name in {".", ".."}:
            raise ValueError("Invalid filename")
        return name
