"""Application service between the UI and the orchestrator graph.

The UI never touches LangGraph directly: it asks this service for threads and
messages, and iterates `stream_reply()` to render progress and tokens.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Literal

from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage
from langgraph.graph.state import CompiledStateGraph

from dao.thread_repository import ChatThread, ThreadRepository
from services.title_service import TitleService

logger = logging.getLogger(__name__)

EventKind = Literal["plan", "tool", "token", "done", "title"]


@dataclass
class StreamEvent:
    kind: EventKind
    data: Any = None
    extra: dict = field(default_factory=dict)


class ChatService:
    def __init__(
        self,
        workflow: CompiledStateGraph,
        threads: ThreadRepository,
        titles: TitleService,
        checkpointer: Any = None,
    ) -> None:
        self._workflow = workflow
        self._threads = threads
        self._titles = titles
        self._checkpointer = checkpointer

    # --- threads -------------------------------------------------------------
    def list_threads(self, search: str | None = None) -> list[ChatThread]:
        return self._threads.list_recent(search=search or None)

    def get_messages(self, thread_id: str) -> list[BaseMessage]:
        state = self._workflow.get_state({"configurable": {"thread_id": thread_id}})
        return list(state.values.get("messages", []))

    def rename_thread(self, thread_id: str, title: str) -> None:
        title = title.strip()[:80]
        if title:
            self._threads.set_title(thread_id, title, generated=True)

    def delete_thread(self, thread_id: str) -> None:
        if self._checkpointer is not None and hasattr(self._checkpointer, "delete_thread"):
            self._checkpointer.delete_thread(thread_id)
        self._threads.delete(thread_id)

    def backfill_titles(self, limit: int = 25) -> int:
        """Name threads created before titles existed, from their first exchange."""
        named = 0
        for thread_id in self._threads.untitled_checkpoint_threads(limit=limit):
            messages = self.get_messages(thread_id)
            question = next((m.content for m in messages if isinstance(m, HumanMessage)), "")
            answer = next((m.content for m in messages if isinstance(m, AIMessage) and m.content), "")
            title, generated = self._titles.generate(str(question), str(answer))
            self._threads.set_title(thread_id, title, generated=generated)
            named += 1
        if named:
            logger.info("Backfilled thread titles", extra={"count": named})
        return named

    # --- chat ----------------------------------------------------------------
    def stream_reply(self, thread_id: str, prompt: str) -> Iterator[StreamEvent]:
        """Run one turn. Yields plan, tool, token events, then `done` with the final message."""
        config = {"configurable": {"thread_id": thread_id}}
        started = time.perf_counter()
        self._threads.touch(thread_id)

        for mode, payload in self._workflow.stream(
            {"messages": [HumanMessage(content=prompt)]},
            config,
            stream_mode=["updates", "messages"],
        ):
            if mode == "messages":
                chunk, meta = payload
                if (
                    meta.get("langgraph_node") == "synthesize"
                    and isinstance(chunk, (AIMessageChunk, AIMessage))
                    and isinstance(chunk.content, str)
                    and chunk.content
                ):
                    yield StreamEvent("token", chunk.content)
            elif mode == "updates":
                for node, update in payload.items():
                    if node == "router" and update:
                        yield StreamEvent("plan", update.get("plan", {}))
                    elif node in ("knowledge_base", "order_tracking", "web_search") and update:
                        for result in update.get("tool_results", []):
                            yield StreamEvent("tool", result)

        messages = self.get_messages(thread_id)
        final = messages[-1] if messages and isinstance(messages[-1], AIMessage) else None
        logger.info(
            "Turn complete",
            extra={"thread_id": thread_id, "ms": round((time.perf_counter() - started) * 1000)},
        )
        yield StreamEvent("done", final)

        # Name the chat after its first exchange, as Claude does.
        thread = self._threads.get(thread_id)
        if thread is not None and not thread.title_generated:
            title, generated = self._titles.generate(prompt, final.content if final else "")
            self._threads.set_title(thread_id, title, generated=generated)
            yield StreamEvent("title", title)
