"""Graph state for the FarmFresh orchestrator."""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

from tools.base import ToolResult

# Sent by the router at the start of every turn so results from earlier turns
# (which the checkpointer would otherwise keep accumulating) are discarded.
RESET_RESULTS: dict[str, Any] = {"__reset__": True}


def merge_tool_results(left: list | None, right: list | None) -> list:
    """Reducer: parallel agents append their results; a leading RESET clears the list."""
    right = right or []
    if right and right[0] == RESET_RESULTS:
        return list(right[1:])
    return (left or []) + right


class Plan(TypedDict, total=False):
    routes: list[str]  # subset of ROUTES, run in parallel
    query: str  # standalone rewrite of the user's question
    order_id: str | None
    reason: str
    blocked: str | None  # guardrail message when the input is refused
    router: str  # "llm" or "heuristic", for observability


class ChatState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    plan: Plan
    tool_results: Annotated[list[ToolResult], merge_tool_results]
