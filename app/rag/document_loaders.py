from __future__ import annotations

import csv
import io
import json
import mimetypes
import uuid
from pathlib import Path
from typing import Protocol

from app.models.schemas import RawDocument
from app.rag.text_cleaning import clean_document_text


class OCRProvider(Protocol):
    def extract_text(self, file_path: Path) -> str:
        raise NotImplementedError


class TesseractOCRProvider:
    def extract_text(self, file_path: Path) -> str:
        try:
            import pytesseract
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError("OCR requires pytesseract and pillow to be installed") from exc
        return pytesseract.image_to_string(Image.open(file_path))


class DocumentLoader:
    supported_extensions = {".pdf", ".docx", ".txt", ".md", ".csv", ".json"}

    def load_path(self, path: Path, document_id: str | None = None) -> list[RawDocument]:
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(path)
        suffix = path.suffix.lower()
        if suffix not in self.supported_extensions:
            raise ValueError(f"Unsupported file type: {suffix}")
        doc_id = document_id or uuid.uuid4().hex
        if suffix == ".pdf":
            return self._load_pdf(path, doc_id)
        if suffix == ".docx":
            return [self._load_docx(path, doc_id)]
        if suffix == ".csv":
            return [self._load_csv(path, doc_id)]
        if suffix == ".json":
            return [self._load_json(path, doc_id)]
        return [self._load_text(path, doc_id)]

    def _load_pdf(self, path: Path, document_id: str) -> list[RawDocument]:
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("PDF ingestion requires pypdf") from exc
        reader = PdfReader(str(path))
        docs: list[RawDocument] = []
        for page_index, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                docs.append(
                    RawDocument(
                        document_id=document_id,
                        filename=path.name,
                        title=path.stem,
                        text=clean_document_text(text),
                        source_type="pdf",
                        metadata={"page_number": page_index},
                    )
                )
        if not docs:
            raise ValueError("PDF did not contain extractable text; enable OCR ingestion for scans")
        return docs

    def _load_docx(self, path: Path, document_id: str) -> RawDocument:
        try:
            from docx import Document
        except ImportError as exc:
            raise RuntimeError("DOCX ingestion requires python-docx") from exc
        document = Document(str(path))
        paragraphs = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
        return RawDocument(
            document_id=document_id,
            filename=path.name,
            title=path.stem,
            text=clean_document_text("\n\n".join(paragraphs)),
            source_type="docx",
        )

    def _load_csv(self, path: Path, document_id: str) -> RawDocument:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        lines = [" | ".join(f"{key}: {value}" for key, value in row.items()) for row in rows]
        return RawDocument(
            document_id=document_id,
            filename=path.name,
            title=path.stem,
            text=clean_document_text("\n".join(lines)),
            source_type="csv",
            metadata={"rows": len(rows)},
        )

    def _load_json(self, path: Path, document_id: str) -> RawDocument:
        data = json.loads(path.read_text(encoding="utf-8"))
        text = json.dumps(data, ensure_ascii=True, indent=2)
        return RawDocument(
            document_id=document_id,
            filename=path.name,
            title=path.stem,
            text=clean_document_text(text),
            source_type="json",
        )

    def _load_text(self, path: Path, document_id: str) -> RawDocument:
        suffix = path.suffix.lower()
        source_type = "markdown" if suffix == ".md" else "txt"
        return RawDocument(
            document_id=document_id,
            filename=path.name,
            title=path.stem,
            text=clean_document_text(path.read_text(encoding="utf-8", errors="replace")),
            source_type=source_type,
        )

    @staticmethod
    def detect_extension(filename: str, content_type: str | None = None) -> str:
        suffix = Path(filename).suffix.lower()
        if suffix:
            return suffix
        guessed = mimetypes.guess_extension(content_type or "")
        return guessed or ".txt"

    @staticmethod
    def bytes_to_text(data: bytes) -> str:
        return io.TextIOWrapper(io.BytesIO(data), encoding="utf-8", errors="replace").read()
