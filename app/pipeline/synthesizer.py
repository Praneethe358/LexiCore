from typing import List, Dict, Any, AsyncGenerator
from openai import AsyncOpenAI  # type: ignore
from app.core.config import settings

class RAGSynthesizer:
    def __init__(self):
        # OpenRouter uses the standard OpenAI client with a custom base_url
        self.client = AsyncOpenAI(
            api_key=settings.OPENROUTER_API_KEY,
            base_url=settings.OPENROUTER_BASE_URL,
            default_headers={
                "HTTP-Referer": "http://localhost:8000",
                "X-Title": settings.PROJECT_NAME
            }
        )

    def _build_system_prompt(self, contexts: List[Dict[str, Any]]) -> str:
        formatted_context = ""
        for idx, doc in enumerate(contexts):
            formatted_context += (
                f"\n--- CONTEXT SNIPPET {idx+1} ---\n"
                f"Source Document: {doc.get('source', 'Unknown')}\n"
                f"Page Number: {doc.get('page_number', 'N/A')}\n"
                f"Content: {doc.get('text')}\n"
            )

        return (
            "You are LexiCore, an enterprise knowledge assistant.\n"
            "Answer the user's question accurately using ONLY the context provided below.\n"
            "If the answer cannot be determined from the context, state clearly that you do not know.\n"
            "Always reference source citations in your explanation (e.g., [Source: sample.pdf, Page 2]).\n\n"
            f"PROVIDED CONTEXT:\n{formatted_context}"
        )

    async def generate_stream_response(
        self, query: str, contexts: List[Dict[str, Any]]
    ) -> AsyncGenerator[str, None]:
        system_prompt = self._build_system_prompt(contexts)

        response_stream = await self.client.chat.completions.create(
            model=settings.DEFAULT_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": query}
            ],
            temperature=0.1,
            stream=True
        )

        async for chunk in response_stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

synthesizer = RAGSynthesizer()
