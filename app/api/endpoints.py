from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks
from pydantic import BaseModel
from typing import List, Dict, Any
from app.pipeline.chunker import chunker
from app.pipeline.retriever import retriever
from app.services.vector_db import vector_db
import uuid

router = APIRouter()

class SearchQuery(BaseModel):
    query: str
    top_candidates: int = 10
    final_top_n: int = 3

def process_and_index_document(file_bytes: bytes, filename: str):
    pages_data = chunker.parse_pdf(file_bytes, filename)
    chunks = chunker.chunk_text_semantically(pages_data)
    if not chunks:
        return
    texts = [c["text"] for c in chunks]
    embeddings = chunker.encoder.encode(texts, convert_to_numpy=True).tolist()
    vector_db.upsert_chunks(chunks, embeddings)

@router.post("/ingest")
async def ingest_document(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are currently supported.")
    file_bytes = await file.read()
    task_id = str(uuid.uuid4())
    background_tasks.add_task(process_and_index_document, file_bytes, file.filename)
    return {
        "status": "processing_queued",
        "task_id": task_id,
        "filename": file.filename,
        "message": "File upload received. Processing in background."
    }

@router.post("/search")
async def search_documents(query_body: SearchQuery):
    # 1. Execute Dense Vector Search
    dense_hits = retriever._dense_search(query_body.query, top_k=query_body.top_candidates)
    
    # 2. Combine with dense results using RRF
    # (Note: Sparse BM25 can be evaluated across active memory chunks or fused with Qdrant payloads)
    fused_candidates = retriever._reciprocal_rank_fusion(
        dense_results=dense_hits, 
        sparse_results=[]
    )

    # 3. Apply Cross-Encoder Reranking
    final_passages = retriever.rerank_chunks(
        query=query_body.query,
        candidates=fused_candidates,
        top_n=query_body.final_top_n
    )

    return {
        "query": query_body.query,
        "retrieved_count": len(final_passages),
        "results": final_passages
    }
