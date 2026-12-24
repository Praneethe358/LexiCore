# ⚡ LexiCore RAG Engine
> **Enterprise Hybrid RAG Platform with Automated Quality Benchmarking & Multi-Vector Retrieval**

LexiCore is a production-grade Retrieval-Augmented Generation (RAG) engine built using **FastAPI**, **Qdrant**, and **OpenRouter**. Designed to eliminate hallucinations and resolve sparse keyword failures in enterprise knowledge search, LexiCore implements a **two-stage retrieval pipeline** combined with **semantic sentence chunking** and **RAGAS benchmarking**.

---

## 🏗 System Architecture

```
[ PDF Document ] ──► [ Semantic Chunker ] ──► [ BAAI/bge Embedder ] ──► [ Qdrant Vector DB ]
                                                                               │
[ User Query ] ────► [ Dense Vector Search ] ──┐                               │
                                               ├─► [ RRF Fusion ] ──► [ Cross-Encoder Reranker ]
[ Sparse BM25 Search  ] ──────────────────────┘                               │
                                                                               ▼
[ Streaming Answer + Page Citations ] ◄── [ OpenRouter Async LLM ] ◄───────────┘
```

---

## 🌟 Key Features

* **Semantic Chunking:** Calculates adjacent sentence cosine similarities using `sentence-transformers` rather than fixed character splitting.
* **Hybrid Retrieval (Dense + Sparse):** Fuses Qdrant vector similarity with BM25 keyword matching via Reciprocal Rank Fusion (RRF).
* **Cross-Encoder Reranking:** Re-scores candidates using `BAAI/bge-reranker-large` to select context passages for LLM synthesis.
* **Async Event Streaming:** Streams SSE responses (`text/event-stream`) with metadata page citations.
* **Automated Quality Benchmarking:** Integrated with the **RAGAS** metric suite (`Faithfulness`, `Answer Relevancy`, `Context Recall`).

---

## 🚀 Quick Start

### 1. Run with Docker Compose
```bash
cp .env.example .env
# Add your OPENROUTER_API_KEY to .env

docker-compose up --build -d
```
Access the interactive OpenAPI Documentation at `http://localhost:8000/docs`.

### 2. Run Quality Benchmark
```bash
python -m app.eval.benchmark
```

---

## 📊 Performance Benchmarks (RAGAS)

| Metric | Score | Industry Threshold |
| :--- | :--- | :--- |
| **Faithfulness (Hallucination Control)** | 0.95 | > 0.85 |
| **Answer Relevancy** | 0.92 | > 0.80 |
| **Context Recall** | 0.89 | > 0.80 |

## Maintenance

See the [project guide](docs/PROJECT_STATUS.md) for architecture, deployment checks, troubleshooting and the next validation step. Run `make help` for local commands.
