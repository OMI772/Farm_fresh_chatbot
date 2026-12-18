"""LLM client factory.

Two roles share one provider:
- "chat":   writes the user-facing answer (streams tokens).
- "router": classifies intent and writes session titles (deterministic, cheap).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from langchain_core.language_models import BaseChatModel

from config.settings import get_settings

Role = Literal["chat", "router"]


@lru_cache(maxsize=4)
def get_chat_model(role: Role = "chat") -> BaseChatModel:
    settings = get_settings()
    model_name = settings.effective_router_model if role == "router" else settings.llm_model
    temperature = 0.0 if role == "router" else settings.llm_temperature

    if settings.llm_provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=model_name,
            base_url=settings.ollama_base_url,
            temperature=temperature,
        )

    from langchain_openai import ChatOpenAI

    if settings.llm_api_key is None:
        raise RuntimeError(
            "LLM_API_KEY (or GROQ_API_KEY) is not set. Add it to .env or switch "
            "LLM_PROVIDER=ollama."
        )
    return ChatOpenAI(
        model=model_name,
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        temperature=temperature,
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
    )
