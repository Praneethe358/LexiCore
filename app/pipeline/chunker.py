import fitz  # type: ignore # PyMuPDF
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer  # type: ignore
import numpy as np  # type: ignore

class SemanticChunker:
    def __init__(self, model_name: str = "BAAI/bge-base-en-v1.5", similarity_threshold: float = 0.75):
        # Load embedding model for evaluating sentence similarities
        self.encoder = SentenceTransformer(model_name)
        self.similarity_threshold = similarity_threshold

    def parse_pdf(self, file_bytes: bytes, filename: str) -> List[Dict[str, Any]]:
        """
        Extracts raw text page-by-page while tracking metadata.
        """
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        pages_data = []
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text("text").strip()
            if text:
                pages_data.append({
                    "page_number": page_num + 1,
                    "text": text,
                    "source": filename
                })
        doc.close()
        return pages_data

    def chunk_text_semantically(self, pages_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Splits text into chunks based on semantic shifts between adjacent sentences.
        """
        chunks = []
        chunk_id = 0

        for page in pages_data:
            # Basic sentence splitting
            sentences = [s.strip() for s in page["text"].split(". ") if s.strip()]
            if not sentences:
                continue

            # Embed sentences to calculate adjacent cosine similarities
            embeddings = self.encoder.encode(sentences, convert_to_numpy=True)
            
            current_chunk = [sentences[0]]
            
            for i in range(len(sentences) - 1):
                # Cosine similarity between sentence[i] and sentence[i+1]
                vec_a = embeddings[i]
                vec_b = embeddings[i + 1]
                similarity = np.dot(vec_a, vec_b) / (np.linalg.norm(vec_a) * np.linalg.norm(vec_b))

                if similarity >= self.similarity_threshold:
                    current_chunk.append(sentences[i + 1])
                else:
                    # Semantic shift detected — finalize current chunk
                    chunk_text = ". ".join(current_chunk) + "."
                    chunks.append({
                        "chunk_id": f"{page['source']}_p{page['page_number']}_c{chunk_id}",
                        "text": chunk_text,
                        "metadata": {
                            "source": page["source"],
                            "page_number": page["page_number"],
                            "sentence_count": len(current_chunk)
                        }
                    })
                    chunk_id += 1
                    current_chunk = [sentences[i + 1]]

            # Append trailing chunk
            if current_chunk:
                chunk_text = ". ".join(current_chunk) + "."
                chunks.append({
                    "chunk_id": f"{page['source']}_p{page['page_number']}_c{chunk_id}",
                    "text": chunk_text,
                    "metadata": {
                        "source": page["source"],
                        "page_number": page["page_number"],
                        "sentence_count": len(current_chunk)
                    }
                })
                chunk_id += 1

        return chunks

# Singleton instance
chunker = SemanticChunker()
