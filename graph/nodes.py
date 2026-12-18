"""Graph nodes: router, the three specialist agents, and the answer writer."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from graph.guardrails import check_input
from graph.prompts import ANSWER_SYSTEM_PROMPT
from graph.router import Decider, decide_routes
from graph.state import RESET_RESULTS, ChatState, Plan
from tools.base import ToolResult
from tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

LLMProvider = Callable[[], BaseChatModel]


def last_human_text(messages: list[BaseMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return message.content if isinstance(message.content, str) else str(message.content)
    return ""


def make_router_node(
    decider_factory: Callable[[], Decider | None], *, web_enabled: bool, max_input_chars: int
):
    def router(state: ChatState) -> dict:
        messages = state.get("messages", [])
        text = last_human_text(messages)
        blocked = check_input(text, max_input_chars)
        if blocked:
            plan = Plan(routes=[], query=text, order_id=None, reason="guardrail",
                        blocked=blocked, router="guardrail")
        else:
            try:
                decider = decider_factory()
            except Exception:  # e.g. no API key: still route with the heuristic
                logger.warning("Router LLM unavailable", exc_info=True)
                decider = None
            decision, source = decide_routes(messages, decider, web_enabled=web_enabled)
            plan = Plan(
                routes=list(decision.routes),
                query=decision.standalone_query or text,
                order_id=decision.order_id,
                reason=decision.reason,
                blocked=None,
                router=source,
            )
        logger.info("Routed message", extra={"routes": plan["routes"], "router": plan["router"]})
        return {"plan": plan, "tool_results": [RESET_RESULTS]}

    return router


def make_agent_node(name: str, run: Callable[[dict], ToolResult]):
    """Wrap a tool as a node. Receives the payload the dispatcher `Send`s it."""

    def agent(task: dict) -> dict:
        started = time.perf_counter()
        try:
            result = run(task)
        except Exception:  # tools should not raise, but never let one kill the turn
            logger.exception("Agent crashed", extra={"agent": name})
            result = ToolResult(tool=name, query=task.get("query", ""), ok=False,
                                content=f"The {name} tool failed.", sources=[])
        logger.info(
            "Agent finished",
            extra={"agent": name, "ok": result["ok"],
                   "ms": round((time.perf_counter() - started) * 1000)},
        )
        return {"tool_results": [result]}

    agent.__name__ = f"{name}_agent"
    return agent


def build_agent_nodes(tools: ToolRegistry) -> dict[str, Callable]:
    return {
        "knowledge_base": make_agent_node("knowledge_base", lambda t: tools.knowledge_base(t["query"])),
        "order_tracking": make_agent_node("order_tracking", lambda t: tools.order_tracking(t.get("order_id"))),
        "web_search": make_agent_node("web_search", lambda t: tools.web_search(t["query"])),
    }


def format_tool_context(results: list[ToolResult]) -> str:
    if not results:
        return ""
    blocks = [
        f'<tool_result tool="{r["tool"]}" ok="{str(r["ok"]).lower()}" query="{r["query"]}">\n'
        f'{r["content"]}\n</tool_result>'
        for r in results
    ]
    return "Tool results for the latest message:\n\n" + "\n\n".join(blocks)


def history_for_llm(messages: list[BaseMessage], window: int) -> list[BaseMessage]:
    """Plain human/assistant turns only: drops our metadata and any tool chatter."""
    turns = [m for m in messages if isinstance(m, (HumanMessage, AIMessage)) and m.content]
    return [type(m)(content=m.content) for m in turns[-window:]]


def make_synthesize_node(llm_provider: LLMProvider, *, history_window: int):
    def synthesize(state: ChatState) -> dict:
        plan = state.get("plan") or {}
        results = [r for r in state.get("tool_results", []) if r != RESET_RESULTS]
        metadata = {
            "routes": plan.get("routes", []),
            "router": plan.get("router"),
            "query": plan.get("query"),
            "sources": [
                {**source, "tool": r["tool"]} for r in results if r["ok"] for source in r["sources"]
            ],
        }

        if plan.get("blocked"):
            return {"messages": [AIMessage(content=plan["blocked"],
                                           additional_kwargs={"farmfresh": metadata})]}

        system = ANSWER_SYSTEM_PROMPT
        context = format_tool_context(results)
        if context:
            system += "\n\n" + context
        prompt = [SystemMessage(content=system),
                  *history_for_llm(state.get("messages", []), history_window)]

        try:
            response = llm_provider().invoke(prompt)
            content = response.content if isinstance(response.content, str) else str(response.content)
        except Exception:
            logger.exception("Answer generation failed")
            content = ("Sorry, I couldn't reach the language model just now. "
                       "Please try again in a moment.")
            metadata["error"] = True
        return {"messages": [AIMessage(content=content, additional_kwargs={"farmfresh": metadata})]}

    return synthesize
