"""Web search tool (DuckDuckGo), for current events and anything outside the KB.

News-type questions ("latest", "today", "headlines") use DuckDuckGo's *news*
endpoint, which returns dated headlines with summaries. General web search
mostly returns site homepages for such questions, which give the answer
writer nothing to report.
"""

from __future__ import annotations

import logging
import re

from config.settings import get_settings
from tools.base import ToolResult, failure

logger = logging.getLogger(__name__)
TOOL = "web_search"
REGION = "us-en"
NEWS_MAX_RESULTS = 10

_NEWS_INTENT = re.compile(
    r"\b(news|headlines?|latest|today'?s?|this week|breaking|recent(ly)?|announce\w*|update[sd]?)\b",
    re.IGNORECASE,
)
# Words that describe the request rather than the topic; they hurt news-search recall.
_NEWS_FILLER = re.compile(
    r"\b(what|are|is|the|top|\d+|news|headlines?|latest|today'?s?|of|in|on|about|this week|"
    r"breaking|recent(ly)?|give|me|show|tell|list|some|any|please)\b|[?!.,]",
    re.IGNORECASE,
)


def is_news_query(query: str) -> bool:
    return bool(_NEWS_INTENT.search(query))


def news_topic(query: str) -> str:
    """'what are the top 10 news of today in agriculture' -> 'agriculture'."""
    topic = " ".join(_NEWS_FILLER.sub(" ", query).split())
    return topic or query


def _search_news(ddgs, query: str) -> list[dict]:
    topic = news_topic(query)
    hits: list[dict] = []
    for timelimit in ("d", "w"):  # today first, widen to this week if thin
        try:
            hits = ddgs.news(topic, region=REGION, timelimit=timelimit,
                             max_results=NEWS_MAX_RESULTS)
        except Exception:
            logger.info("News search returned nothing", extra={"timelimit": timelimit})
            hits = []
        if len(hits) >= 3:
            break
    return hits


def _search_text(ddgs, query: str) -> list[dict]:
    try:
        return ddgs.text(query, region=REGION, max_results=get_settings().web_search_max_results)
    except Exception:  # ddgs raises when there are no results
        logger.info("Text search returned nothing")
        return []


def web_search(query: str) -> ToolResult:
    from ddgs import DDGS

    try:
        ddgs = DDGS(timeout=10)
        hits = _search_news(ddgs, query) if is_news_query(query) else []
        kind = "news" if hits else "web"
        if not hits:
            hits = _search_text(ddgs, query)
    except Exception:
        logger.exception("Web search failed")
        return failure(TOOL, query, "Web search is temporarily unavailable.")

    if not hits:
        return failure(TOOL, query, "The web search returned no results.")

    blocks, sources = [], []
    for i, hit in enumerate(hits, start=1):
        title = hit.get("title", "")
        url = hit.get("url") or hit.get("href", "")
        body = hit.get("body", "")
        meta = ", ".join(x for x in (hit.get("source"), (hit.get("date") or "")[:10]) if x)
        blocks.append(f"[W{i}] {title}" + (f" ({meta})" if meta else "") + f"\n{url}\n{body}")
        sources.append({
            "id": f"W{i}",
            "title": f"{title} · {meta}" if meta else title,
            "url": url,
            "snippet": body[:240],
        })

    header = f"{kind.title()} search results for '{query}':\n\n"
    logger.info("Web search done", extra={"kind": kind, "results": len(hits)})
    return ToolResult(tool=TOOL, query=query, ok=True, content=header + "\n\n".join(blocks),
                      sources=sources)
