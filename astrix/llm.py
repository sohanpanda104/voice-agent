"""Small non-streaming calls to the local Ollama model (routing, memory upkeep)."""

from __future__ import annotations

from openai import AsyncOpenAI

from astrix.config import settings

# Ollama ignores the key; a dummy value keeps the client from reading OPENAI_API_KEY.
_client = AsyncOpenAI(base_url=settings.llm_base_url, api_key="ollama")


async def complete(messages: list[dict], *, max_tokens: int = 200, temperature: float = 0.0) -> str:
    response = await _client.chat.completions.create(
        model=settings.llm_model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    return response.choices[0].message.content or ""
