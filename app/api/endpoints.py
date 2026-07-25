from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks
from app.pipeline.chunker import chunker
from app.services.vector_db import vector_db
import uuid

router = APIRouter()

def process_and_index_document(file_bytes: bytes, filename: str):
    """Background task function to process and index documents asynchronously."""
    # 1. Parse PDF pages
    pages_data = chunker.parse_pdf(file_bytes, filename)
    
    # 2. Perform semantic chunking
    chunks = chunker.chunk_text_semantically(pages_data)
    
    if not chunks:
        return

    # 3. Generate dense embeddings for chunks
    texts = [c["text"] for c in chunks]
    embeddings = chunker.encoder.encode(texts, convert_to_numpy=True).tolist()

    # 4. Upsert to Qdrant Vector Database
    vector_db.upsert_chunks(chunks, embeddings)

@router.post("/ingest")
async def ingest_document(
    background_tasks: BackgroundTasks, 
    file: UploadFile = File(...)
):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are currently supported.")

    file_bytes = await file.read()
    task_id = str(uuid.uuid4())

    # Offload chunking and vector storage to a background task
    background_tasks.add_task(process_and_index_document, file_bytes, file.filename)

    return {
        "status": "processing_queued",
        "task_id": task_id,
        "filename": file.filename,
        "message": "File upload received. Processing in background."
    }
