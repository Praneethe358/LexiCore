from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from app.core.config import settings
from typing import List, Dict, Any

class VectorDBService:
    def __init__(self):
        self.client = QdrantClient(host=settings.QDRANT_HOST, port=settings.QDRANT_PORT)
        self.collection_name = "lexicore_documents"
        self._ensure_collection_exists()

    def _ensure_collection_exists(self):
        """Creates the collection if it doesn't already exist in Qdrant."""
        collections = [c.name for c in self.client.get_collections().collections]
        if self.collection_name not in collections:
            # BAAI/bge-base-en-v1.5 produces 768-dimensional embeddings
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=768, distance=Distance.COSINE)
            )

    def health_check(self) -> bool:
        try:
            self.client.get_collections()
            return True
        except Exception:
            return False

    def upsert_chunks(self, chunks: List[Dict[str, Any]], embeddings: List[List[float]]):
        """Upserts embedded document chunks into Qdrant with payload metadata."""
        points = []
        for idx, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            points.append(
                PointStruct(
                    id=idx,  # In production, use a hash/UUID string
                    vector=embedding,
                    payload={
                        "text": chunk["text"],
                        "source": chunk["metadata"]["source"],
                        "page_number": chunk["metadata"]["page_number"],
                        "chunk_id": chunk["chunk_id"]
                    }
                )
            )
        self.client.upsert(collection_name=self.collection_name, points=points)

vector_db = VectorDBService()
