"""Generate a short, human-readable title for a chat from its first exchange."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage

from graph.prompts import TITLE_PROMPT

logger = logging.getLogger(__name__)

MAX_TITLE_CHARS = 48
_STOPWORDS = {
    "a", "an", "the", "i", "my", "me", "is", "are", "do", "does", "can", "could", "should",
    "how", "what", "when", "where", "why", "which", "please", "to", "for", "of", "you", "your",
    "hi", "hello", "hey", "and", "or", "if", "it", "in", "on", "at", "with", "about", "be",
    "will", "would", "this", "that", "there", "so", "get", "tell", "explain", "give", "any", "often", "much", "many",
}


def clean_title(raw: str) -> str:
    title = raw.strip().splitlines()[0] if raw.strip() else ""
    title = re.sub(r"^(title\s*:\s*)", "", title, flags=re.IGNORECASE)
    title = title.strip(" \"'`*#.:;!?")
    title = re.sub(r"\s+", " ", title)
    if len(title) > MAX_TITLE_CHARS:
        title = title[: MAX_TITLE_CHARS - 1].rsplit(" ", 1)[0] + "…"
    return title


def fallback_title(question: str) -> str:
    """Keyword title when the LLM is unavailable: first meaningful words, title-cased."""
    words = re.findall(r"[A-Za-z0-9][\w-]*", question)
    keep = [w for w in words if w.lower() not in _STOPWORDS] or words
    title = " ".join(w if w.isupper() else w.capitalize() for w in keep[:5])
    return clean_title(title) or "New chat"


class TitleService:
    def __init__(self, llm_provider: Callable[[], BaseChatModel]) -> None:
        self._llm_provider = llm_provider

    def generate(self, question: str, answer: str = "") -> tuple[str, bool]:
        """Return (title, generated_by_llm)."""
        try:
            prompt = TITLE_PROMPT.format(question=question[:500], answer=answer[:500])
            response = self._llm_provider().invoke([HumanMessage(content=prompt)])
            title = clean_title(str(response.content))
            if len(title) >= 2:
                return title, True
        except Exception:
            logger.warning("Title generation failed; using fallback", exc_info=True)
        return fallback_title(question), False
