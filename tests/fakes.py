"""Fake tools and models for offline tests."""

from __future__ import annotations

from itertools import cycle

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from tools.base import ToolResult
from tools.registry import ToolRegistry


class RecordingTools:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None]] = []

    def knowledge_base(self, query: str) -> ToolResult:
        self.calls.append(("knowledge_base", query))
        return ToolResult(tool="knowledge_base", query=query, ok=True,
                          content="[FF-004] Water deeply 1-2 times a week.",
                          sources=[{"id": "FF-004", "title": "Tomato watering"}])

    def order_tracking(self, order_id: str | None) -> ToolResult:
        self.calls.append(("order_tracking", order_id))
        return ToolResult(tool="order_tracking", query=order_id or "", ok=True,
                          content='{"status": "OUT_FOR_DELIVERY"}',
                          sources=[{"id": order_id or "", "title": f"Order {order_id}"}])

    def web_search(self, query: str) -> ToolResult:
        self.calls.append(("web_search", query))
        return ToolResult(tool="web_search", query=query, ok=True, content="[W1] news",
                          sources=[{"id": "W1", "title": "News", "url": "https://example.com"}])

    def registry(self) -> ToolRegistry:
        return ToolRegistry(self.knowledge_base, self.order_tracking, self.web_search)


def fake_llm(text: str = "Here is your answer [FF-004].") -> GenericFakeChatModel:
    return GenericFakeChatModel(messages=cycle([AIMessage(content=text)]))
