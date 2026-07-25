from typing import List, Dict, Any
import numpy as np  # type: ignore
from rank_bm25 import BM25Okapi  # type: ignore
from sentence_transformers import CrossEncoder  # type: ignore
from app.services.vector_db import vector_db
from app.pipeline.chunker import chunker

class HybridRetriever:
    def __init__(self, reranker_model_name: str = "BAAI/bge-reranker-large"):
        # Initialize Cross-Encoder model for precision reranking
        self.reranker = CrossEncoder(reranker_model_name)

    def _dense_search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """Vector search via Qdrant cosine similarity."""
        query_vector = chunker.encoder.encode(query, convert_to_numpy=True).tolist()
        
        search_result = vector_db.client.search(
            collection_name=vector_db.collection_name,
            query_vector=query_vector,
            limit=top_k
        )
        
        results = []
        for hit in search_result:
            results.append({
                "chunk_id": hit.payload.get("chunk_id"),
                "text": hit.payload.get("text"),
                "source": hit.payload.get("source"),
                "page_number": hit.payload.get("page_number"),
                "score": hit.score
            })
        return results

    def _sparse_search(self, query: str, all_chunks: List[Dict[str, Any]], top_k: int = 10) -> List[Dict[str, Any]]:
        """Keyword search using BM25."""
        if not all_chunks:
            return []

        tokenized_corpus = [c["text"].lower().split() for c in all_chunks]
        bm25 = BM25Okapi(tokenized_corpus)
        
        tokenized_query = query.lower().split()
        scores = bm25.get_scores(tokenized_query)
        
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            if scores[idx] > 0:  # Ignore non-matching documents
                results.append({
                    "chunk_id": all_chunks[idx]["chunk_id"],
                    "text": all_chunks[idx]["text"],
                    "source": all_chunks[idx]["metadata"]["source"],
                    "page_number": all_chunks[idx]["metadata"]["page_number"],
                    "score": float(scores[idx])
                })
        return results

    def _reciprocal_rank_fusion(
        self, 
        dense_results: List[Dict[str, Any]], 
        sparse_results: List[Dict[str, Any]], 
        k: int = 60
    ) -> List[Dict[str, Any]]:
        """Merges sparse and dense search results using Reciprocal Rank Fusion (RRF)."""
        rrf_scores = {}
        chunk_map = {}

        # Process dense results
        for rank, doc in enumerate(dense_results):
            cid = doc["chunk_id"]
            chunk_map[cid] = doc
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (k + rank + 1))

        # Process sparse results
        for rank, doc in enumerate(sparse_results):
            cid = doc["chunk_id"]
            chunk_map[cid] = doc
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (k + rank + 1))

        # Sort chunks by final combined RRF score
        sorted_cids = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        
        fused_results = []
        for cid, score in sorted_cids:
            doc = chunk_map[cid]
            doc["rrf_score"] = score
            fused_results.append(doc)
            
        return fused_results

    def rerank_chunks(self, query: str, candidates: List[Dict[str, Any]], top_n: int = 3) -> List[Dict[str, Any]]:
        """Re-scores candidate chunks with a Cross-Encoder model."""
        if not candidates:
            return []

        # Prepare pairs for cross-encoder input: (query, passage_text)
        pairs = [[query, doc["text"]] for doc in candidates]
        scores = self.reranker.predict(pairs)

        for idx, doc in enumerate(candidates):
            doc["rerank_score"] = float(scores[idx])

        # Sort by reranker relevance score
        reranked_results = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
        return reranked_results[:top_n]

retriever = HybridRetriever()
