"""Knowledge-base tool (RAG retrieval)."""

from __future__ import annotations

import logging

from tools.base import ToolResult, failure

logger = logging.getLogger(__name__)
TOOL = "knowledge_base"


def search_knowledge_base(query: str) -> ToolResult:
    from rag.retriever import retrieve

    try:
        chunks = retrieve(query)
    except Exception:
        logger.exception("Knowledge base search failed")
        return failure(TOOL, query, "The knowledge base is temporarily unavailable.")

    if not chunks:
        return failure(TOOL, query, "No relevant documents were found in the knowledge base.")

    content = "\n\n".join(f"[{c.document_id}] {c.title}\n{c.content}" for c in chunks)
    # One source per document, nearest chunk wins.
    sources: dict[str, dict] = {}
    for chunk in chunks:
        sources.setdefault(chunk.document_id, chunk.as_source())
    return ToolResult(
        tool=TOOL, query=query, ok=True, content=content, sources=list(sources.values())
    )
