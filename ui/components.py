"""Streamlit view components. Pure rendering + callbacks; no business logic."""

from __future__ import annotations

import html
import logging
import uuid
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import streamlit as st
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from config.settings import Settings
from dao.thread_repository import ChatThread
from services.chat_service import ChatService

logger = logging.getLogger("farmfresh.ui")

CSS_PATH = Path(__file__).parent / "styles.css"
USER_AVATAR = "🧑‍🌾"
ASSISTANT_AVATAR = "🌱"

ROUTE_LABELS = {
    "knowledge_base": ("📚", "Knowledge base"),
    "order_tracking": ("🚚", "Order tracking"),
    "web_search": ("🌐", "Web search"),
    "general": ("💬", "Conversation"),
}

SUGGESTIONS = [
    ("🍅", "How often should I water tomato plants?"),
    ("🚚", "Track my order FF1001"),
    ("🪱", "Can I put fresh manure around my tomatoes?"),
    ("📦", "My order arrived damaged. What should I do?"),
]


# ---------------------------------------------------------------- state ----
def load_css() -> None:
    st.html(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>")


def init_state() -> None:
    st.session_state.setdefault("thread_id", str(uuid.uuid4()))
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("thread_title", None)
    st.session_state.setdefault("request_times", [])


def start_new_chat() -> None:
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.messages = []
    st.session_state.thread_title = None


def open_thread(chat: ChatService, thread: ChatThread) -> None:
    st.session_state.thread_id = thread.thread_id
    st.session_state.messages = chat.get_messages(thread.thread_id)
    st.session_state.thread_title = thread.title


def queue_prompt(prompt: str) -> None:
    st.session_state.pending_prompt = prompt


def allow_request(limit_per_minute: int) -> bool:
    now = datetime.now(timezone.utc)
    recent = [t for t in st.session_state.request_times if now - t < timedelta(minutes=1)]
    if len(recent) >= limit_per_minute:
        st.session_state.request_times = recent
        return False
    st.session_state.request_times = [*recent, now]
    return True


# -------------------------------------------------------------- sidebar ----
def _group_threads(threads: list[ChatThread]) -> OrderedDict[str, list[ChatThread]]:
    today = datetime.now(timezone.utc).astimezone().date()
    groups: OrderedDict[str, list[ChatThread]] = OrderedDict(
        (label, []) for label in ("Today", "Yesterday", "Previous 7 days", "Older")
    )
    for thread in threads:
        day = thread.updated_at.astimezone().date()
        if day == today:
            groups["Today"].append(thread)
        elif day == today - timedelta(days=1):
            groups["Yesterday"].append(thread)
        elif day > today - timedelta(days=7):
            groups["Previous 7 days"].append(thread)
        else:
            groups["Older"].append(thread)
    return groups


def _rename(chat: ChatService, thread_id: str) -> None:
    new_title = st.session_state.get(f"rename-{thread_id}", "")
    chat.rename_thread(thread_id, new_title)
    if thread_id == st.session_state.thread_id:
        st.session_state.thread_title = new_title.strip() or st.session_state.thread_title


def _delete(chat: ChatService, thread_id: str) -> None:
    chat.delete_thread(thread_id)
    if thread_id == st.session_state.thread_id:
        start_new_chat()


def render_sidebar(chat: ChatService, settings: Settings) -> None:
    with st.sidebar:
        st.html(
            '<div class="ff-brand"><div class="ff-logo">🌾</div>'
            "<div><b>FarmFresh AI</b><small>Grow smarter · eat fresher</small></div></div>"
        )
        st.button("✚  New chat", type="primary", use_container_width=True, on_click=start_new_chat)
        search = st.text_input(
            "Search chats", placeholder="🔍  Search chats", label_visibility="collapsed"
        )

        try:
            threads = chat.list_threads(search=search)
        except Exception:
            logger.exception("Could not load threads")
            st.warning("Chat history is unavailable right now.")
            threads = []

        if not threads:
            st.caption("No chats yet. Ask something to start one." if not search else "No match.")

        for label, items in _group_threads(threads).items():
            if not items:
                continue
            st.html(f'<div class="ff-group-label">{label}</div>')
            for thread in items:
                active = thread.thread_id == st.session_state.thread_id
                key_prefix = "thread-active-" if active else "thread-"
                row, menu = st.columns([0.86, 0.14], gap=None, vertical_alignment="center")
                with row:
                    st.button(
                        thread.title,
                        key=f"{key_prefix}{thread.thread_id}",
                        help=thread.title,
                        use_container_width=True,
                        on_click=open_thread,
                        args=(chat, thread),
                    )
                with menu, st.popover("⋮", use_container_width=True):
                    st.text_input("Rename", value=thread.title, key=f"rename-{thread.thread_id}")
                    left, right = st.columns(2)
                    left.button("Save", key=f"save-{thread.thread_id}", on_click=_rename,
                                args=(chat, thread.thread_id), use_container_width=True)
                    right.button("Delete", key=f"del-{thread.thread_id}", on_click=_delete,
                                 args=(chat, thread.thread_id), use_container_width=True)

        _render_status(settings)


def _render_status(settings: Settings) -> None:
    def flag(on: bool, on_text: str = "on", off_text: str = "off") -> str:
        return f'<span class="{"on" if on else "off"}">{on_text if on else off_text}</span>'

    model = html.escape(settings.llm_model)
    st.html(
        '<div class="ff-status">'
        f"<b>Model</b> · {model}<br>"
        f"<b>Web search</b> · {flag(settings.enable_web_search)}<br>"
        f"<b>Order tool</b> · {flag(settings.order_tool_transport == 'mcp', 'via MCP', 'local')}<br>"
        f"<b>Env</b> · {html.escape(settings.app_env)}"
        "</div>"
    )


# ----------------------------------------------------------------- main ----
def render_welcome() -> None:
    st.html(
        '<div class="ff-hero">'
        '<div class="ff-hero-badge">🌱 FarmFresh AI assistant</div>'
        "<h1>Grow smarter, <span>eat fresher.</span></h1>"
        "<p>Ask about soil, compost, watering and pests, track a FarmFresh order, "
        "or check what's new in farming. Answers cite their sources.</p>"
        '<div class="ff-capabilities">'
        "<span>📚 15 expert guides</span><span>🚚 Order tracking</span>"
        "<span>🌐 Web search</span><span>🔌 MCP tools</span></div>"
        "</div>"
    )
    st.html('<div class="ff-section-label">Try asking</div>')
    with st.container(key="suggestions"):
        cols = st.columns(2)
        for i, (icon, text) in enumerate(SUGGESTIONS):
            cols[i % 2].button(
                f"{icon}  **{text}**",
                key=f"suggest-{i}",
                use_container_width=True,
                on_click=queue_prompt,
                args=(text,),
            )


def render_thread_header(title: str | None, count: int) -> None:
    safe = html.escape(title or "New conversation")
    st.html(
        f'<div class="ff-thread-header"><div class="ff-dot">🌿</div>'
        f"<div><h2>{safe}</h2><small>{count} messages</small></div></div>"
    )


def route_chips(metadata: dict) -> str:
    chips = []
    for route in metadata.get("routes") or []:
        icon, label = ROUTE_LABELS.get(route, ("🔧", route))
        chips.append(f'<span class="ff-chip {route}">{icon} {label}</span>')
    if metadata.get("router") == "heuristic":
        chips.append('<span class="ff-chip router">fallback routing</span>')
    return f'<div class="ff-chips">{"".join(chips)}</div>' if chips else ""


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Sources · {len(sources)}"):
        rows = []
        for source in sources:
            title = html.escape(source.get("title") or "")
            if source.get("url"):
                title = f'<a href="{html.escape(source["url"])}" target="_blank">{title}</a>'
            snippet = html.escape((source.get("snippet") or "")[:140])
            rows.append(
                f'<div class="ff-source"><code>{html.escape(source.get("id", ""))}</code>'
                f"<div>{title}<br><span>{snippet}</span></div></div>"
            )
        st.html("".join(rows))


def _log_feedback(key: str) -> None:
    logger.info("User feedback", extra={"key": key, "value": st.session_state.get(key)})


def render_assistant_extras(message: AIMessage, key: str) -> None:
    metadata = message.additional_kwargs.get("farmfresh", {})
    chips = route_chips(metadata)
    if chips:
        st.html(chips)
    render_sources(metadata.get("sources", []))
    st.feedback("thumbs", key=key, on_change=_log_feedback, args=(key,))


def render_history(messages: list[BaseMessage]) -> None:
    for i, message in enumerate(messages):
        if isinstance(message, HumanMessage):
            with st.chat_message("user", avatar=USER_AVATAR):
                st.html('<span class="ff-user-marker"></span>')
                st.markdown(message.content)
        elif isinstance(message, AIMessage) and message.content:
            with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
                st.html('<span class="ff-assistant-marker"></span>')
                st.markdown(message.content)
                render_assistant_extras(message, key=f"fb-{st.session_state.thread_id}-{i}")


def render_startup_error(exc: Exception) -> None:
    st.html(
        '<div class="ff-hero"><div class="ff-hero-badge">⚠️ Setup needed</div>'
        "<h1>FarmFresh can't start <span>yet.</span></h1>"
        "<p>The app could not connect to its database or load its settings.</p></div>"
    )
    st.markdown(
        "**Check:**\n"
        "1. `.env` exists (copy `.env.example`) and `DATABASE_URL` is right.\n"
        "2. PostgreSQL with pgvector is running (`docker compose up -d db`).\n"
        "3. The knowledge base is ingested (`python -m rag.ingestion`)."
    )
    with st.expander("Error details"):
        st.code(f"{type(exc).__name__}: {exc}")
