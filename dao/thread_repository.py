"""Chat thread metadata (title, timestamps) stored next to LangGraph checkpoints.

LangGraph's checkpointer stores *messages* per `thread_id` but has no notion of
a title or of "last active". This small table adds that, so the sidebar can show
named sessions ordered by recency without scanning every checkpoint.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from psycopg_pool import ConnectionPool

# One statement per entry: the pool uses prepare_threshold=0 (required by
# LangGraph's PostgresSaver), and Postgres cannot prepare multi-statement strings.
SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS chat_threads (
        thread_id        TEXT PRIMARY KEY,
        title            TEXT        NOT NULL DEFAULT 'New chat',
        title_generated  BOOLEAN     NOT NULL DEFAULT FALSE,
        created_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
        updated_at       TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    "CREATE INDEX IF NOT EXISTS chat_threads_updated_at_idx ON chat_threads (updated_at DESC)",
)


@dataclass(frozen=True)
class ChatThread:
    thread_id: str
    title: str
    title_generated: bool
    created_at: datetime
    updated_at: datetime


class ThreadRepository:
    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def ensure_schema(self) -> None:
        with self._pool.connection() as conn:
            for statement in SCHEMA_STATEMENTS:
                conn.execute(statement)

    def touch(self, thread_id: str) -> None:
        """Create the thread row if needed and mark it as just used."""
        with self._pool.connection() as conn:
            conn.execute(
                """
                INSERT INTO chat_threads (thread_id) VALUES (%s)
                ON CONFLICT (thread_id) DO UPDATE SET updated_at = now()
                """,
                (thread_id,),
            )

    def get(self, thread_id: str) -> ChatThread | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                "SELECT * FROM chat_threads WHERE thread_id = %s", (thread_id,)
            ).fetchone()
        return ChatThread(**row) if row else None

    def set_title(self, thread_id: str, title: str, *, generated: bool) -> None:
        with self._pool.connection() as conn:
            conn.execute(
                """
                INSERT INTO chat_threads (thread_id, title, title_generated)
                VALUES (%s, %s, %s)
                ON CONFLICT (thread_id)
                DO UPDATE SET title = EXCLUDED.title, title_generated = EXCLUDED.title_generated
                """,
                (thread_id, title, generated),
            )

    def list_recent(self, limit: int = 100, search: str | None = None) -> list[ChatThread]:
        query = "SELECT * FROM chat_threads"
        params: list[object] = []
        if search:
            query += " WHERE title ILIKE %s"
            params.append(f"%{search}%")
        query += " ORDER BY updated_at DESC LIMIT %s"
        params.append(limit)
        with self._pool.connection() as conn:
            rows = conn.execute(query, params).fetchall()
        return [ChatThread(**row) for row in rows]

    def delete(self, thread_id: str) -> None:
        with self._pool.connection() as conn:
            conn.execute("DELETE FROM chat_threads WHERE thread_id = %s", (thread_id,))

    def untitled_checkpoint_threads(self, limit: int = 25) -> list[str]:
        """Threads that have checkpoints but no metadata row (created before this table)."""
        with self._pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT c.thread_id
                FROM checkpoints c
                LEFT JOIN chat_threads t ON t.thread_id = c.thread_id
                WHERE t.thread_id IS NULL
                LIMIT %s
                """,
                (limit,),
            ).fetchall()
        return [row["thread_id"] for row in rows]
