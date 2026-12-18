"""Order-tracking tool. Calls the order service in-process or through MCP."""

from __future__ import annotations

import json
import logging

from config.settings import get_settings
from services.order_service import get_order_status
from tools.base import ToolResult, failure

logger = logging.getLogger(__name__)
TOOL = "order_tracking"


def track_order(order_id: str | None) -> ToolResult:
    if not order_id:
        return failure(
            TOOL, "", "No order ID was given. Ask the user for their FarmFresh order ID (e.g. FF1001)."
        )

    try:
        if get_settings().order_tool_transport == "mcp":
            from services.mcp_client import call_tool

            status = call_tool("track_order", {"order_id": order_id})
        else:
            status = get_order_status(order_id)
    except Exception:
        logger.exception("Order lookup failed", extra={"order_id": order_id})
        return failure(TOOL, order_id, "The order system is temporarily unavailable.")

    if not isinstance(status, dict) or "error" in status:
        return failure(TOOL, order_id, f"Order {order_id} was not found.")
    return ToolResult(
        tool=TOOL,
        query=order_id,
        ok=True,
        content=json.dumps(status),
        sources=[{"id": order_id, "title": f"Order {order_id}", "snippet": status["status"]}],
    )
