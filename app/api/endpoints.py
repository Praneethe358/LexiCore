from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List, Dict, Any
from app.pipeline.chunker import chunker
from app.pipeline.retriever import retriever
from app.pipeline.synthesizer import synthesizer
from app.services.vector_db import vector_db
import uuid
import json

router = APIRouter()

class SearchQuery(BaseModel):
    query: str
    top_candidates: int = 10
    final_top_n: int = 3

class RAGQuery(BaseModel):
    query: str
    stream: bool = True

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
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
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
    dense_hits = retriever._dense_search(query_body.query, top_k=query_body.top_candidates)
    fused_candidates = retriever._reciprocal_rank_fusion(dense_hits, [])
    final_passages = retriever.rerank_chunks(query_body.query, fused_candidates, top_n=query_body.final_top_n)
    return {
        "query": query_body.query,
        "retrieved_count": len(final_passages),
        "results": final_passages
    }

@router.post("/query")
async def rag_query(query_body: RAGQuery):
    # 1. Retrieve top passages via Hybrid + Reranker pipeline
    dense_hits = retriever._dense_search(query_body.query, top_k=10)
    fused_candidates = retriever._reciprocal_rank_fusion(dense_hits, [])
    passages = retriever.rerank_chunks(query_body.query, fused_candidates, top_n=3)

    if not passages:
        raise HTTPException(status_code=444, detail="No relevant context found in vector database.")

    # Extract source citation summaries
    citations = [
        {"source": p["source"], "page": p["page_number"], "rerank_score": p.get("rerank_score")}
        for p in passages
    ]

    async def event_generator():
        # First send citation metadata as JSON header frame
        yield f"DATA: {json.dumps({'citations': citations})}\n\n"
        
        # Stream response tokens chunk by chunk
        async for token in synthesizer.generate_stream_response(query_body.query, passages):
            yield token

    return StreamingResponse(event_generator(), media_type="text/event-stream")
