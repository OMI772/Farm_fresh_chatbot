"""FarmFresh MCP server.

Exposes FarmFresh capabilities over the Model Context Protocol so that any MCP
client (Claude Desktop, Claude Code, an IDE agent, or this app's own orchestrator)
can use them without knowing how they are implemented.

Tools:     track_order, search_knowledge_base, list_documents
Resources: farmfresh://policy, farmfresh://documents/{document_id}
Prompts:   grounded_answer

Run:
    python -m mcp_server.server                                   # stdio (default)
    MCP_TRANSPORT=streamable-http python -m mcp_server.server     # HTTP on :8000/mcp
"""

from __future__ import annotations

import os

from mcp.server.fastmcp import FastMCP

from config.settings import PROJECT_ROOT
from services.order_service import get_order_status

KB_DIR = PROJECT_ROOT / "data" / "knowledge_base"
POLICY_PATH = PROJECT_ROOT / "data" / "farmfresh_policy.md"

mcp = FastMCP(
    "farmfresh",
    instructions=(
        "FarmFresh tools: order tracking and a farming/gardening knowledge base. "
        "Cite knowledge-base answers with their document ID."
    ),
    host=os.getenv("MCP_HOST", "127.0.0.1"),
    port=int(os.getenv("MCP_PORT", "8000")),
)


@mcp.tool()
def track_order(order_id: str) -> dict:
    """Get the delivery status and estimated delivery of a FarmFresh order (e.g. FF1001)."""
    return get_order_status(order_id)


@mcp.tool()
def search_knowledge_base(query: str, k: int = 4) -> list[dict]:
    """Search the FarmFresh farming and policy knowledge base. Returns the closest
    passages with their document IDs. Requires the vector database to be ingested."""
    from rag.retriever import retrieve

    return [
        {"document_id": c.document_id, "title": c.title, "content": c.content,
         "score": round(1 - c.distance, 3)}
        for c in retrieve(query, k=max(1, min(k, 10)))
    ]


@mcp.tool()
def list_documents() -> list[dict]:
    """List every knowledge-base document with its ID and title."""
    from rag.ingestion import load_documents

    return [
        {"document_id": d.metadata["document_id"], "title": d.metadata["title"],
         "topic": d.metadata["topic"]}
        for d in load_documents(KB_DIR)
    ]


@mcp.resource("farmfresh://policy", mime_type="text/markdown")
def answering_policy() -> str:
    """The FarmFresh answering and safety policy."""
    return POLICY_PATH.read_text(encoding="utf-8")


@mcp.resource("farmfresh://documents/{document_id}", mime_type="text/markdown")
def document(document_id: str) -> str:
    """Full text of one knowledge-base document, e.g. FF-004."""
    matches = sorted(KB_DIR.glob(f"{document_id.upper()}_*.md"))
    if not matches:
        raise ValueError(f"Unknown document {document_id}")
    return matches[0].read_text(encoding="utf-8")


@mcp.prompt()
def grounded_answer(question: str) -> str:
    """Prompt template: answer a farming question using only the knowledge base."""
    return (
        "Use the search_knowledge_base tool to answer the question below. Answer only "
        "from the returned passages, cite document IDs like [FF-004], and say so if the "
        f"passages do not contain the answer.\n\nQuestion: {question}"
    )


def main() -> None:
    transport = os.getenv("MCP_TRANSPORT", "stdio")
    mcp.run(transport=transport)  # type: ignore[arg-type]


if __name__ == "__main__":
    main()
