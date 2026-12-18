"""PostgreSQL connection pool shared by the checkpointer and repositories."""

from __future__ import annotations

import logging

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from config.settings import Settings

logger = logging.getLogger(__name__)


def create_connection_pool(settings: Settings) -> ConnectionPool:
    """Open a pool and fail fast with a clear message if the database is unreachable."""
    pool = ConnectionPool(
        conninfo=settings.psycopg_url,
        min_size=settings.db_pool_min_size,
        max_size=settings.db_pool_max_size,
        open=False,
        # Recycle connections so a restarted DB or idle timeout never leaves dead ones.
        max_lifetime=30 * 60,
        check=ConnectionPool.check_connection,
        kwargs={
            # LangGraph's PostgresSaver requires autocommit + dict rows.
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
        },
    )
    pool.open(wait=True, timeout=15)
    logger.info("PostgreSQL pool opened", extra={"max_size": settings.db_pool_max_size})
    return pool


def ping(pool: ConnectionPool) -> bool:
    try:
        with pool.connection() as conn:
            conn.execute("SELECT 1")
        return True
    except Exception:  # pragma: no cover - only reached when the DB is down
        logger.exception("Database ping failed")
        return False
