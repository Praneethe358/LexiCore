import json
import asyncio
from datasets import Dataset  # type: ignore
from ragas import evaluate  # type: ignore
from ragas.metrics import faithfulness, answer_relevancy, context_recall  # type: ignore
from langchain_community.chat_models import ChatOpenAI  # type: ignore
from langchain_community.embeddings import HuggingFaceEmbeddings  # type: ignore
from app.pipeline.retriever import retriever
from app.pipeline.synthesizer import synthesizer
from app.core.config import settings

async def run_benchmark():
    # Load test dataset
    with open("app/eval/test_dataset.json", "r") as f:
        test_cases = json.load(f)

    questions = []
    answers = []
    contexts = []
    ground_truths = []

    print("🚀 Running pipeline queries for evaluation dataset...")

    for case in test_cases:
        query = case["question"]
        
        # 1. Retrieve passages
        dense_hits = retriever._dense_search(query, top_k=10)
        fused_candidates = retriever._reciprocal_rank_fusion(dense_hits, [])
        passages = retriever.rerank_chunks(query, fused_candidates, top_n=3)
        
        retrieved_texts = [p["text"] for p in passages]

        # 2. Generate full answer string from stream
        full_answer = ""
        async for token in synthesizer.generate_stream_response(query, passages):
            full_answer += token

        questions.append(query)
        answers.append(full_answer)
        contexts.append(retrieved_texts)
        ground_truths.append(case["ground_truth"])

    # Prepare dataset format required by RAGAS
    data = {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths
    }
    dataset = Dataset.from_dict(data)

    # Configure OpenRouter evaluator LLM for RAGAS scoring
    evaluator_llm = ChatOpenAI(
        model_name=settings.DEFAULT_MODEL,
        openai_api_key=settings.OPENROUTER_API_KEY,
        openai_api_base=settings.OPENROUTER_BASE_URL
    )
    evaluator_embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-base-en-v1.5")

    print("📊 Calculating RAGAS Quality Benchmarks...")
    results = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy, context_recall],
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
        raise_exceptions=False
    )

    print("\n================ RAGAS BENCHMARK RESULTS ================")
    print(results)
    print("=========================================================\n")

if __name__ == "__main__":
    asyncio.run(run_benchmark())
