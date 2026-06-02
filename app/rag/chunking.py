from __future__ import annotations

import hashlib
from dataclasses import dataclass

from app.models.schemas import Chunk, ChunkMetadata, RawDocument
from app.rag.text_cleaning import clean_document_text


@dataclass(frozen=True)
class ChunkingConfig:
    chunk_size: int = 900
    chunk_overlap: int = 160
    min_chunk_size: int = 80

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size")


class DocumentChunker:
    def __init__(self, config: ChunkingConfig | None = None) -> None:
        self.config = config or ChunkingConfig()

    def chunk(self, documents: list[RawDocument]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for document in documents:
            chunks.extend(self._chunk_one(document))
        return chunks

    def _chunk_one(self, document: RawDocument) -> list[Chunk]:
        text = clean_document_text(document.text)
        spans = self._recursive_spans(text)
        output: list[Chunk] = []
        for index, (start, end) in enumerate(spans):
            chunk_text = text[start:end].strip()
            if len(chunk_text) < self.config.min_chunk_size and output:
                previous = output[-1]
                previous.text = f"{previous.text}\n{chunk_text}".strip()
                previous.metadata.end_char = end
                continue
            chunk_id = self._chunk_id(document.document_id, index, chunk_text)
            metadata = ChunkMetadata(
                document_id=document.document_id,
                chunk_id=chunk_id,
                filename=document.filename,
                page_number=self._as_int(document.metadata.get("page_number")),
                section=self._section_for_chunk(document, chunk_text),
                title=document.title,
                parent_id=f"{document.document_id}:parent:{index // 4}",
                source_type=document.source_type,
                start_char=start,
                end_char=end,
            )
            output.append(Chunk(text=chunk_text, metadata=metadata))
        return output

    def _recursive_spans(self, text: str) -> list[tuple[int, int]]:
        spans: list[tuple[int, int]] = []
        start = 0
        length = len(text)
        while start < length:
            target_end = min(start + self.config.chunk_size, length)
            end = self._best_boundary(text, start, target_end)
            if end <= start:
                end = target_end
            spans.append((start, end))
            if end >= length:
                break
            start = max(0, end - self.config.chunk_overlap)
        return spans

    @staticmethod
    def _best_boundary(text: str, start: int, target_end: int) -> int:
        if target_end >= len(text):
            return len(text)
        window_start = max(start + 1, target_end - 180)
        boundary_candidates = [
            text.rfind("\n\n", window_start, target_end),
            text.rfind("\n", window_start, target_end),
            text.rfind(". ", window_start, target_end),
            text.rfind(" ", window_start, target_end),
        ]
        return max(boundary_candidates)

    @staticmethod
    def _chunk_id(document_id: str, index: int, text: str) -> str:
        digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
        return f"{document_id}:chunk:{index}:{digest}"

    @staticmethod
    def _as_int(value: object) -> int | None:
        if value is None:
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _section_for_chunk(document: RawDocument, chunk_text: str) -> str | None:
        section = document.metadata.get("section")
        if isinstance(section, str) and section.strip():
            return section.strip()
        for line in chunk_text.splitlines():
            stripped = line.strip()
            if stripped and len(stripped) < 90 and not stripped.endswith("."):
                return stripped
        return None
