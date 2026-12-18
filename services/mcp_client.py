"""Minimal synchronous MCP client used by the orchestrator.

It talks to the FarmFresh MCP server (`mcp_server/server.py`) either over
streamable HTTP (when `MCP_SERVER_URL` is set, e.g. a separate container) or by
spawning it as a stdio subprocess. LangGraph nodes are synchronous here, so each
call runs its own short-lived event loop.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from config.settings import PROJECT_ROOT, get_settings


class MCPToolError(RuntimeError):
    pass


def _parse_result(result: Any) -> Any:
    if result.isError:
        text = " ".join(getattr(c, "text", "") for c in result.content)
        raise MCPToolError(text or "MCP tool returned an error")
    structured = getattr(result, "structuredContent", None)
    if structured is not None:
        # FastMCP wraps non-object return values as {"result": ...}.
        return structured.get("result", structured) if len(structured) == 1 else structured
    texts = [c.text for c in result.content if getattr(c, "type", "") == "text"]
    joined = "\n".join(texts)
    try:
        return json.loads(joined)
    except json.JSONDecodeError:
        return joined


async def _call_over_session(read, write, tool: str, arguments: dict) -> Any:
    async with ClientSession(read, write) as session:
        await session.initialize()
        return _parse_result(await session.call_tool(tool, arguments))


async def _call(tool: str, arguments: dict) -> Any:
    settings = get_settings()
    if settings.mcp_server_url:
        from mcp.client.streamable_http import streamablehttp_client

        async with streamablehttp_client(settings.mcp_server_url) as (read, write, _):
            return await _call_over_session(read, write, tool, arguments)

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_server.server"],
        env={**os.environ, "MCP_TRANSPORT": "stdio"},
        cwd=str(PROJECT_ROOT),
    )
    async with stdio_client(params) as (read, write):
        return await _call_over_session(read, write, tool, arguments)


def call_tool(tool: str, arguments: dict, timeout: float | None = None) -> Any:
    """Call one MCP tool and return its parsed result."""
    timeout = timeout or get_settings().mcp_timeout_seconds
    try:
        return asyncio.run(asyncio.wait_for(_call(tool, arguments), timeout))
    except MCPToolError:
        raise
    except Exception as exc:  # timeouts, spawn failures, transport errors
        raise MCPToolError(f"MCP call '{tool}' failed: {exc!r}") from exc
