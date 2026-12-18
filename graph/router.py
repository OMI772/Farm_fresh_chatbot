"""Intent router: decides which tools a message needs.

The LLM returns a structured `RouteDecision`. If that call fails (provider down,
malformed output), a keyword heuristic takes over, so routing never blocks a reply.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Sequence
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from graph.prompts import ROUTER_PROMPT
from services.order_service import extract_order_id

logger = logging.getLogger(__name__)

Route = Literal["knowledge_base", "order_tracking", "web_search", "general"]
ROUTES: tuple[str, ...] = ("knowledge_base", "order_tracking", "web_search", "general")


class RouteDecision(BaseModel):
    """Which tools to call for the user's latest message."""

    routes: list[Route] = Field(min_length=1, max_length=3, description="Routes to run.")
    standalone_query: str = Field(description="The latest message rewritten to stand alone.")
    order_id: str | None = Field(default=None, description="FarmFresh order ID, e.g. FF1001.")
    reason: str = Field(default="", description="One short sentence explaining the choice.")


Decider = Callable[[Sequence[BaseMessage]], RouteDecision]

_KB_WORDS = re.compile(
    r"compost|manure|fertili[sz]er|soil|ph\b|tomato|water|mulch|pest|aphid|leaf|spot|"
    r"blight|seedling|transplant|container|irrigat|nutrient|nitrogen|organic|return|"
    r"refund|damaged|missing|delivery|deliver|policy|crop|plant|garden",
    re.IGNORECASE,
)
_WEB_WORDS = re.compile(
    r"latest|news|today'?s|current|price|weather|forecast|this (week|year)|20\d\d",
    re.IGNORECASE,
)
_SMALL_TALK = re.compile(
    r"^\s*(hi|hello|hey|thanks|thank you|good (morning|evening|afternoon)|who are you|"
    r"what can you do)\b",
    re.IGNORECASE,
)


def heuristic_decision(messages: Sequence[BaseMessage]) -> RouteDecision:
    """Keyword fallback used when the LLM router is unavailable (and in tests)."""
    text = _last_human_text(messages)
    routes: list[str] = []
    order_id = extract_order_id(text)
    if order_id or re.search(r"\b(track|my order|order status)\b", text, re.IGNORECASE):
        routes.append("order_tracking")
    if _WEB_WORDS.search(text):
        routes.append("web_search")
    # "When will my order be delivered?" is an order question, not a policy one.
    kb_text = re.sub(r"deliver\w*", "", text, flags=re.IGNORECASE) if routes else text
    if _KB_WORDS.search(kb_text):
        routes.append("knowledge_base")
    if not routes:
        routes = ["general"] if _SMALL_TALK.search(text) or len(text) < 25 else ["knowledge_base"]
    return RouteDecision(
        routes=routes[:3], standalone_query=text, order_id=order_id, reason="keyword heuristic"
    )


def llm_decider(llm: BaseChatModel) -> Decider:
    structured = llm.with_structured_output(RouteDecision, method="function_calling")

    def decide(messages: Sequence[BaseMessage]) -> RouteDecision:
        transcript = [m for m in messages if isinstance(m, (HumanMessage, AIMessage))][-6:]
        clean = [type(m)(content=m.content) for m in transcript]
        return structured.invoke([SystemMessage(content=ROUTER_PROMPT), *clean])

    return decide


def normalize(decision: RouteDecision, *, web_enabled: bool) -> RouteDecision:
    """Enforce invariants the LLM may break: valid order id, 'general' alone, flags."""
    routes = list(dict.fromkeys(decision.routes))
    if not web_enabled and "web_search" in routes:
        routes.remove("web_search")
    if "general" in routes and len(routes) > 1:
        routes.remove("general")
    if not routes:
        routes = ["general"]
    order_id = extract_order_id(decision.order_id or "") or extract_order_id(
        decision.standalone_query
    )
    return decision.model_copy(update={"routes": routes, "order_id": order_id})


def decide_routes(
    messages: Sequence[BaseMessage], decider: Decider | None, *, web_enabled: bool
) -> tuple[RouteDecision, str]:
    """Run the LLM decider, falling back to the heuristic. Returns (decision, source)."""
    if decider is not None:
        try:
            decision = decider(messages)
            # The order ID in the user's own words beats the LLM's extraction.
            if not decision.order_id:
                decision.order_id = extract_order_id(_last_human_text(messages))
            return normalize(decision, web_enabled=web_enabled), "llm"
        except Exception:
            logger.warning("LLM router failed; using heuristic", exc_info=True)
    return normalize(heuristic_decision(messages), web_enabled=web_enabled), "heuristic"


def _last_human_text(messages: Sequence[BaseMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage) and isinstance(message.content, str):
            return message.content
    return ""
