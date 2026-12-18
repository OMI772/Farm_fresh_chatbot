"""Orchestrator graph.

    START -> router -> (fan-out, in parallel) knowledge_base | order_tracking | web_search
                    \\-> synthesize (for "general" or a blocked message)
    agents -> synthesize -> END

The router writes a `Plan`; `dispatch` turns each planned route into a `Send`, so a
message like "track FF1001 and what's your returns policy?" runs the order and
knowledge-base agents at the same time. `synthesize` waits for all of them and
writes one grounded answer.
"""

from __future__ import annotations

from collections.abc import Callable

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Send

from graph.nodes import build_agent_nodes, make_router_node, make_synthesize_node
from graph.router import Decider
from graph.state import ChatState
from tools.registry import ToolRegistry

AGENT_ROUTES = ("knowledge_base", "order_tracking", "web_search")


def dispatch(state: ChatState) -> list[Send] | str:
    plan = state.get("plan") or {}
    if plan.get("blocked"):
        return "synthesize"
    sends = [
        Send(route, {"query": plan.get("query", ""), "order_id": plan.get("order_id")})
        for route in plan.get("routes", [])
        if route in AGENT_ROUTES
    ]
    return sends or "synthesize"


def build_workflow(
    *,
    tools: ToolRegistry,
    chat_llm: Callable[[], BaseChatModel],
    router_decider: Callable[[], Decider | None],
    checkpointer: BaseCheckpointSaver | None = None,
    web_enabled: bool = True,
    max_input_chars: int = 2000,
    history_window: int = 12,
) -> CompiledStateGraph:
    builder = StateGraph(ChatState)
    builder.add_node(
        "router",
        make_router_node(router_decider, web_enabled=web_enabled, max_input_chars=max_input_chars),
    )
    for name, node in build_agent_nodes(tools).items():
        builder.add_node(name, node)
    builder.add_node("synthesize", make_synthesize_node(chat_llm, history_window=history_window))

    builder.add_edge(START, "router")
    builder.add_conditional_edges("router", dispatch, [*AGENT_ROUTES, "synthesize"])
    for name in AGENT_ROUTES:
        builder.add_edge(name, "synthesize")
    builder.add_edge("synthesize", END)
    return builder.compile(checkpointer=checkpointer)
