"""Use an isolated collection and deterministic vectors, without model downloads."""
import os
import unittest
from unittest.mock import patch

from qdrant_client import QdrantClient


class RetrievalTest(unittest.TestCase):
    def test_nearest_passage_preserves_citation(self):
        with (patch.dict(os.environ, {"OPENROUTER_API_KEY": "offline"}),
              patch("qdrant_client.QdrantClient", return_value=QdrantClient(":memory:"))):
            from app.services.vector_db import vector_db
            from app.pipeline.synthesizer import RAGSynthesizer

        chunks = [
            {"text": text, "metadata": {"source": "sample.pdf", "page_number": n},
             "chunk_id": str(n)}
            for n, text in enumerate(["Invoice example", "Qdrant stores vectors"], start=1)
        ]
        vectors = [[1.0, 0.0] + [0.0] * 766, [0.0, 1.0] + [0.0] * 766]
        vector_db.upsert_chunks(chunks, vectors)
        hits = vector_db.client.search(collection_name=vector_db.collection_name,
                                       query_vector=vectors[1], limit=1)
        self.assertEqual(hits[0].payload["chunk_id"], "2")
        prompt = RAGSynthesizer()._build_system_prompt([hits[0].payload])
        self.assertIn("Source Document: sample.pdf", prompt)
        self.assertIn("Page Number: 2", prompt)
        self.assertIn("Qdrant stores vectors", prompt)
        self.assertNotIn("Invoice example", prompt)
