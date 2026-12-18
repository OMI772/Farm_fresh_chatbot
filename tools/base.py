"""Common result type for every tool."""

from __future__ import annotations

import re
from typing import TypedDict

_HEADER_LINE = re.compile(r"^\s*(#.*|Document ID:.*|Topic:.*)$", re.MULTILINE)


class Source(TypedDict, total=False):
    id: str
    title: str
    snippet: str
    url: str
    score: float


class ToolResult(TypedDict):
    tool: str  # knowledge_base | order_tracking | web_search
    query: str
    ok: bool  # False = the tool failed or found nothing usable
    content: str  # text handed to the answer-writing LLM
    sources: list[Source]  # shown to the user as citations


def failure(tool: str, query: str, message: str) -> ToolResult:
    return ToolResult(tool=tool, query=query, ok=False, content=message, sources=[])


def clean_snippet(text: str, limit: int = 240) -> str:
    """Body text for display: drops Markdown headings and the KB header fields."""
    body = " ".join(_HEADER_LINE.sub("", text).split())
    return body if len(body) <= limit else body[: limit - 1].rsplit(" ", 1)[0] + "…"
