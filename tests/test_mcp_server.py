"""End-to-end MCP check: spawn the server over stdio and call it like a real client."""

from services.mcp_client import call_tool


def test_track_order_over_mcp_stdio():
    result = call_tool("track_order", {"order_id": "FF1001"}, timeout=60)
    assert result["status"] == "OUT_FOR_DELIVERY"


def test_list_documents_over_mcp_stdio():
    docs = call_tool("list_documents", {}, timeout=60)
    assert len(docs) == 15
