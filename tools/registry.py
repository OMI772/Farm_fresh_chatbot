"""The set of tools the orchestrator can dispatch to.

Injected into the graph so tests can swap in fakes without a database or network.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from tools.base import ToolResult


@dataclass(frozen=True)
class ToolRegistry:
    knowledge_base: Callable[[str], ToolResult]
    order_tracking: Callable[[str | None], ToolResult]
    web_search: Callable[[str], ToolResult]


def default_registry() -> ToolRegistry:
    from tools.knowledge_base import search_knowledge_base
    from tools.orders import track_order
    from tools.web_search import web_search

    return ToolRegistry(
        knowledge_base=search_knowledge_base,
        order_tracking=track_order,
        web_search=web_search,
    )
