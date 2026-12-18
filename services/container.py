"""Composition root: builds every long-lived object once per process."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from langgraph.checkpoint.postgres import PostgresSaver
from psycopg_pool import ConnectionPool

from config.settings import Settings, get_settings
from core.llm import get_chat_model
from core.logging import setup_logging
from dao.db_conn import create_connection_pool
from dao.thread_repository import ThreadRepository
from graph.router import llm_decider
from graph.workflow import build_workflow
from services.chat_service import ChatService
from services.title_service import TitleService
from tools.registry import default_registry

logger = logging.getLogger(__name__)


@dataclass
class Container:
    settings: Settings
    pool: ConnectionPool
    chat: ChatService


def build_container() -> Container:
    settings = get_settings()
    setup_logging(settings.log_level, settings.log_json)

    pool = create_connection_pool(settings)
    checkpointer = PostgresSaver(pool)
    checkpointer.setup()
    threads = ThreadRepository(pool)
    threads.ensure_schema()

    workflow = build_workflow(
        tools=default_registry(),
        chat_llm=lambda: get_chat_model("chat"),
        router_decider=lambda: llm_decider(get_chat_model("router")),
        checkpointer=checkpointer,
        web_enabled=settings.enable_web_search,
        max_input_chars=settings.max_input_chars,
        history_window=settings.history_window,
    )
    chat = ChatService(
        workflow=workflow,
        threads=threads,
        titles=TitleService(lambda: get_chat_model("router")),
        checkpointer=checkpointer,
    )
    logger.info("FarmFresh container ready", extra={"env": settings.app_env})
    return Container(settings=settings, pool=pool, chat=chat)
