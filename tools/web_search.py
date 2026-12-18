"""Web search tool (DuckDuckGo), for current events and anything outside the KB."""

from __future__ import annotations

import logging

from config.settings import get_settings
from tools.base import ToolResult, failure

logger = logging.getLogger(__name__)
TOOL = "web_search"


def web_search(query: str) -> ToolResult:
    from ddgs import DDGS

    try:
        hits = DDGS(timeout=10).text(
            query, region="us-en", max_results=get_settings().web_search_max_results
        )
    except Exception:
        logger.exception("Web search failed")
        return failure(TOOL, query, "Web search is temporarily unavailable.")

    if not hits:
        return failure(TOOL, query, "The web search returned no results.")

    content = "\n\n".join(
        f"[W{i}] {h.get('title', '')}\n{h.get('href', '')}\n{h.get('body', '')}"
        for i, h in enumerate(hits, start=1)
    )
    sources = [
        {"id": f"W{i}", "title": h.get("title", ""), "url": h.get("href", ""),
         "snippet": h.get("body", "")[:240]}
        for i, h in enumerate(hits, start=1)
    ]
    return ToolResult(tool=TOOL, query=query, ok=True, content=content, sources=sources)
