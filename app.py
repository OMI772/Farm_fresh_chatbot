"""FarmFresh AI — Streamlit entry point.

    streamlit run app.py
"""

from __future__ import annotations

import logging

import streamlit as st

from services.container import Container, build_container
from ui.components import (
    ASSISTANT_AVATAR,
    ROUTE_LABELS,
    USER_AVATAR,
    allow_request,
    init_state,
    load_css,
    render_assistant_extras,
    render_history,
    render_sidebar,
    render_startup_error,
    render_thread_header,
    render_welcome,
)

logger = logging.getLogger("farmfresh.app")


@st.cache_resource(show_spinner="Warming up FarmFresh…")
def get_container() -> Container:
    container = build_container()
    try:
        container.chat.backfill_titles()  # name chats created before titles existed
    except Exception:
        logger.warning("Title backfill skipped", exc_info=True)
    return container


def handle_prompt(container: Container, prompt: str) -> bool:
    """Run one turn. Returns True when the chat was just given a title."""
    settings = container.settings
    if not allow_request(settings.rate_limit_per_minute):
        st.toast("You're sending messages quickly. Please wait a moment.", icon="⏳")
        return False

    with st.chat_message("user", avatar=USER_AVATAR):
        st.html('<span class="ff-user-marker"></span>')
        st.markdown(prompt)

    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        st.html('<span class="ff-assistant-marker"></span>')
        status = st.status("Reading your question…", expanded=False)
        answer_box = st.empty()
        streamed = ""
        final = None
        titled = False
        try:
            for event in container.chat.stream_reply(st.session_state.thread_id, prompt):
                if event.kind == "plan":
                    routes = event.data.get("routes") or []
                    names = ", ".join(ROUTE_LABELS.get(r, ("", r))[1] for r in routes)
                    status.update(label=f"Routing to {names or 'a direct answer'}…")
                    if event.data.get("query") and event.data.get("query") != prompt:
                        status.write(f"Searching for: *{event.data['query']}*")
                elif event.kind == "tool":
                    icon, label = ROUTE_LABELS.get(event.data["tool"], ("🔧", event.data["tool"]))
                    outcome = "done" if event.data["ok"] else "nothing usable"
                    status.write(f"{icon} {label}: {outcome}")
                    status.update(label="Writing the answer…")
                elif event.kind == "token":
                    streamed += event.data
                    answer_box.markdown(streamed + " ▌")
                elif event.kind == "done":
                    final = event.data
                elif event.kind == "title":
                    st.session_state.thread_title = event.data
                    titled = True
        except Exception:
            logger.exception("Turn failed")
            status.update(label="Something went wrong", state="error")
            answer_box.error("Sorry, something went wrong. Please try again.")
            return False

        if final is None:
            status.update(label="No answer was produced", state="error")
            return False
        answer_box.markdown(final.content)
        routes = final.additional_kwargs.get("farmfresh", {}).get("routes") or ["general"]
        status.update(
            label=" · ".join(ROUTE_LABELS.get(r, ("", r))[1] for r in routes),
            state="complete",
        )
        index = len(st.session_state.messages) + 1
        render_assistant_extras(final, key=f"fb-{st.session_state.thread_id}-{index}")

    st.session_state.messages = container.chat.get_messages(st.session_state.thread_id)
    return titled


def main() -> None:
    st.set_page_config(
        page_title="FarmFresh AI",
        page_icon="🌱",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    load_css()

    try:
        container = get_container()
    except Exception as exc:  # DB down, missing settings, ...
        logger.exception("Startup failed")
        render_startup_error(exc)
        st.stop()

    init_state()
    messages = st.session_state.messages

    # Read the input first: the box is pinned to the bottom wherever it is called,
    # and knowing about a new prompt lets us skip the welcome screen on this run.
    prompt = st.chat_input("Ask about crops, soil, pests, or your order…",
                           max_chars=container.settings.max_input_chars)
    prompt = prompt or st.session_state.pop("pending_prompt", None)

    if messages or prompt:
        render_thread_header(st.session_state.thread_title, len(messages))
        render_history(messages)
    else:
        render_welcome()

    if prompt and handle_prompt(container, prompt):
        st.rerun()  # first answer named the chat: refresh header and sidebar

    # Rendered last so a title generated during this run shows immediately.
    render_sidebar(container.chat, container.settings)


if __name__ == "__main__":
    main()
