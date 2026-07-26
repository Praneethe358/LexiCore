import os
from typing import List, Dict, Any, AsyncGenerator
from openai import AsyncOpenAI  # type: ignore
from app.core.config import settings

class RAGSynthesizer:
    def __init__(self):
        # Initializes Async OpenAI Client
        self.client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)

    def _build_system_prompt(self, contexts: List[Dict[str, Any]]) -> str:
        """Formats passages into a grounded context prompt."""
        formatted_context = ""
        for idx, doc in enumerate(contexts):
            formatted_context += (
                f"\n--- CONTEXT SNIPPET {idx+1} ---\n"
                f"Source Document: {doc.get('source', 'Unknown')}\n"
                f"Page Number: {doc.get('page_number', 'N/A')}\n"
                f"Content: {doc.get('text')}\n"
            )

        system_prompt = (
            "You are LexiCore, an enterprise knowledge assistant.\n"
            "Answer the user's question accurately using ONLY the context provided below.\n"
            "If the answer cannot be determined from the context, state clearly that you do not know.\n"
            "Always reference source citations in your explanation (e.g., [Source: sample.pdf, Page 2]).\n\n"
            f"PROVIDED CONTEXT:\n{formatted_context}"
        )
        return system_prompt

    async def generate_stream_response(
        self, query: str, contexts: List[Dict[str, Any]]
    ) -> AsyncGenerator[str, None]:
        """Streams LLM tokens while preserving citations."""
        system_prompt = self._build_system_prompt(contexts)

        # Call OpenAI Chat Completions with streaming
        response_stream = await self.client.chat.completions.create(
            model="gpt-3.5-turbo",  # or gpt-4o/gpt-4o-mini
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": query}
            ],
            temperature=0.1,  # Low temperature to minimize hallucination
            stream=True
        )

        async for chunk in response_stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

synthesizer = RAGSynthesizer()
