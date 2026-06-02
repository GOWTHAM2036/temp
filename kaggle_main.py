import os
import asyncio
import pandas as pd
from pathlib import Path
import uuid
import sys

# Ensure the 'app' package can be imported if running from the project root
sys.path.append(os.getcwd())

from app.config import get_settings
from app.database.repository import MetadataRepository
from app.embeddings.providers import GoogleGeminiEmbeddingProvider, HashEmbeddingProvider
from app.retrievers.vector_store import ChromaVectorStore, InMemoryVectorStore
from app.retrievers.ensemble import EnsembleRetriever
from app.retrievers.validation import RetrievalValidator
from app.retrievers.compression import ContextCompressor
from app.rag.answering import GroundedAnswerPolicy
from app.rag.chunking import DocumentChunker
from app.services.document_service import DocumentService
from app.agents.graph import RAGGraph
from app.memory.store import ConversationMemory

async def run_kaggle_pipeline():
    """
    Standalone RAG pipeline for Kaggle notebooks.
    Reads queries from a CSV, processes them against indexed documents,
    and outputs a submission CSV.
    """
    settings = get_settings()
    
    # Environment variables for Kaggle paths
    input_csv = os.getenv("KAGGLE_INPUT_CSV", "test.csv")
    output_csv = os.getenv("KAGGLE_OUTPUT_CSV", "submission.csv")
    docs_dir = os.getenv("KAGGLE_DOCS_DIR", "documents")
    
    print(f"--- Kaggle RAG Assistant Pipeline ---")
    print(f"Input CSV:  {input_csv}")
    print(f"Output CSV: {output_csv}")
    print(f"Docs Dir:   {docs_dir}")
    print(f"Vector Store: {settings.vector_store}")

    # 1. Initialize Components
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
    memory = ConversationMemory()
    validator = RetrievalValidator(min_score=settings.similarity_threshold)
    compressor = ContextCompressor()
    retriever = EnsembleRetriever(vector_store)
    
    graph = RAGGraph(
        retriever=retriever,
        memory=memory,
        validator=validator,
        compressor=compressor,
        answer_policy=GroundedAnswerPolicy(),
    )
    
    doc_service = DocumentService(
        settings=settings,
        repository=repository,
        vector_store=vector_store,
        chunker=DocumentChunker(),
    )

    # 2. Index Documents
    docs_path = Path(docs_dir)
    if docs_path.exists():
        print(f"\nIndexing documents...")
        files_to_process = []
        for ext in [".pdf", ".docx", ".txt", ".md", ".csv", ".json"]:
            files_to_process.extend(list(docs_path.glob(f"**/*{ext}")))
        
        for file_path in files_to_process:
            if file_path.is_file():
                print(f"  [+] {file_path.name}")
                try:
                    doc_service.ingest_local_file(file_path, trace_id="kaggle-init")
                except Exception as e:
                    print(f"      Error: {e}")
        print(f"Indexing complete. {len(doc_service.list_documents())} documents in repository.")
    else:
        print(f"\nWarning: Documents directory '{docs_dir}' not found. Using existing index if available.")

    # 3. Process Queries
    if not os.path.exists(input_csv):
        print(f"\nError: Input CSV '{input_csv}' not found. Please provide a query file.")
        return

    df = pd.read_csv(input_csv)
    # Support both 'question' and 'query' column names
    col_name = 'question' if 'question' in df.columns else ('query' if 'query' in df.columns else None)
    
    if col_name is None:
        print(f"\nError: Input CSV must have a 'question' or 'query' column. Columns found: {df.columns.tolist()}")
        return

    print(f"\nProcessing {len(df)} queries...")
    results = []
    for idx, row in df.iterrows():
        question = row[col_name]
        print(f"  [{idx+1}/{len(df)}] Query: {question[:60]}...")
        
        # Use a unique session for each query to avoid context leakage in batch mode
        # or use a stable session ID if context across queries is desired.
        session_id = f"kaggle-batch-{uuid.uuid4().hex[:8]}"
        
        response = await graph.run(
            question=question,
            session_id=session_id,
            trace_id=f"kaggle-query-{idx}",
            top_k=settings.retrieval_top_k
        )
        
        results.append({
            "id": row.get("id", idx),
            "question": question,
            "answer": response.answer,
            "confidence": response.confidence,
            "citations_count": len(response.citations)
        })

    # 4. Save Results
    output_df = pd.DataFrame(results)
    output_df.to_csv(output_csv, index=False)
    print(f"\nSuccess! Results saved to '{output_csv}'")
    print(f"Sample output:\n{output_df.head(2)}")

if __name__ == "__main__":
    asyncio.run(run_kaggle_pipeline())
