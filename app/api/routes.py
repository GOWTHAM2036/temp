from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse

from app.config import Settings, get_settings
from app.database.repository import MetadataRepository
from app.embeddings.providers import GoogleGeminiEmbeddingProvider, HashEmbeddingProvider
from app.memory.store import ConversationMemory
from app.models.schemas import (
    ChatRequest,
    ChatResponse,
    DocumentRecord,
    HealthResponse,
    SearchRequest,
    SearchResponse,
    UploadResponse,
)
from app.monitoring.logging import new_trace_id, traced
from app.rag.answering import GroundedAnswerPolicy
from app.rag.chunking import DocumentChunker
from app.retrievers.compression import ContextCompressor
from app.retrievers.ensemble import EnsembleRetriever
from app.retrievers.validation import RetrievalValidator
from app.retrievers.vector_store import ChromaVectorStore, InMemoryVectorStore
from app.services.chat_service import ChatService
from app.services.document_service import DocumentService
from app.services.search_service import SearchService

router = APIRouter()


class ServiceContainer:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        embedder = (
            GoogleGeminiEmbeddingProvider(settings.google_api_key, settings.embedding_model)
            if settings.google_api_key and settings.vector_store == "chroma"
            else HashEmbeddingProvider()
        )
        vector_store = (
            ChromaVectorStore(embedder, str(settings.chroma_path))
            if settings.vector_store == "chroma"
            else InMemoryVectorStore(embedder)
        )
        repository = MetadataRepository(settings.sqlite_path)
        self.memory = ConversationMemory()
        self.validator = RetrievalValidator(min_score=settings.similarity_threshold)
        self.compressor = ContextCompressor()
        self.retriever = EnsembleRetriever(vector_store)
        from app.agents.graph import RAGGraph

        graph = RAGGraph(
            retriever=self.retriever,
            memory=self.memory,
            validator=self.validator,
            compressor=self.compressor,
            answer_policy=GroundedAnswerPolicy(),
        )
        self.documents = DocumentService(
            settings=settings,
            repository=repository,
            vector_store=vector_store,
            chunker=DocumentChunker(),
        )
        self.search = SearchService(self.retriever, self.validator, self.compressor)
        self.chat = ChatService(graph)


_container: ServiceContainer | None = None


def get_container(settings: Settings = Depends(get_settings)) -> ServiceContainer:
    global _container
    if _container is None:
        _container = ServiceContainer(settings)
    return _container


@router.get("/health", response_model=HealthResponse)
async def health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    return HealthResponse(status="ok", service=settings.app_name, version="0.1.0")


@router.post("/upload", response_model=UploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    container: ServiceContainer = Depends(get_container),
) -> UploadResponse:
    trace_id = new_trace_id()
    try:
        with traced("upload", trace_id, filename=file.filename):
            return await container.documents.upload(file, trace_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/batch-query/csv")
async def batch_query_csv(
    file: UploadFile = File(...),
    container: ServiceContainer = Depends(get_container),
) -> StreamingResponse:
    import csv
    import io
    import pandas as pd

    trace_id = new_trace_id()
    content = await file.read()
    df = pd.read_csv(io.BytesIO(content))
    
    col_name = 'question' if 'question' in df.columns else ('query' if 'query' in df.columns else None)
    if col_name is None:
        raise HTTPException(status_code=400, detail="CSV must have a 'question' or 'query' column")
    
    results = []
    for idx, row in df.iterrows():
        question = row[col_name]
        response = await container.chat.chat(
            message=question,
            session_id=f"batch-{trace_id}",
            top_k=8,
            trace_id=f"{trace_id}-{idx}"
        )
        results.append({
            "id": row.get("id", idx),
            "question": question,
            "answer": response.answer,
            "confidence": response.confidence
        })
    
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=["id", "question", "answer", "confidence"])
    writer.writeheader()
    writer.writerows(results)
    
    output.seek(0)
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=results_{file.filename}"},
    )


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    container: ServiceContainer = Depends(get_container),
) -> ChatResponse | StreamingResponse:
    trace_id = new_trace_id()
    with traced("chat", trace_id, session_id=request.session_id):
        response = await container.chat.chat(
            message=request.message,
            session_id=request.session_id,
            top_k=request.top_k,
            trace_id=trace_id,
        )
    if not request.stream:
        return response
    return StreamingResponse(_stream_answer(response), media_type="text/plain")


async def _stream_answer(response: ChatResponse) -> AsyncIterator[str]:
    for token in response.answer.split(" "):
        yield token + " "
        await asyncio.sleep(0)


@router.post("/search", response_model=SearchResponse)
async def search(
    request: SearchRequest,
    container: ServiceContainer = Depends(get_container),
) -> SearchResponse:
    trace_id = new_trace_id()
    with traced("search", trace_id):
        return container.search.search(request.query, request.top_k, trace_id)


@router.get("/documents", response_model=list[DocumentRecord])
async def documents(container: ServiceContainer = Depends(get_container)) -> list[DocumentRecord]:
    return container.documents.list_documents()


@router.get("/documents/export/csv")
async def export_documents_csv(
    container: ServiceContainer = Depends(get_container),
) -> StreamingResponse:
    import csv
    import io

    docs = container.documents.list_documents()
    output = io.StringIO()
    writer = csv.DictWriter(
        output,
        fieldnames=["document_id", "filename", "title", "source_type", "chunk_count", "created_at"],
    )
    writer.writeheader()
    for doc in docs:
        writer.writerow(doc.model_dump())

    output.seek(0)
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=documents.csv"},
    )


@router.delete("/documents")
async def delete_document_query(
    document_id: str = Query(..., min_length=1),
    container: ServiceContainer = Depends(get_container),
) -> dict[str, object]:
    removed = container.documents.delete_document(document_id)
    if not removed:
        raise HTTPException(status_code=404, detail="document not found")
    return {"deleted": True, "document_id": document_id}


@router.delete("/documents/{document_id}")
async def delete_document_path(
    document_id: str,
    container: ServiceContainer = Depends(get_container),
) -> dict[str, object]:
    removed = container.documents.delete_document(document_id)
    if not removed:
        raise HTTPException(status_code=404, detail="document not found")
    return {"deleted": True, "document_id": document_id}
