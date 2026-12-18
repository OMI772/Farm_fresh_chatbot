"""Regression: every SQL string sent through the pool must be a single statement,
because prepared statements (prepare_threshold=0) reject multi-command strings."""

import re

from dao import thread_repository
from dao.thread_repository import SCHEMA_STATEMENTS, ThreadRepository


class _RecordingConn:
    def __init__(self, log):
        self.log = log

    def execute(self, sql, params=None):
        self.log.append(sql)
        return self

    def fetchone(self):
        return None

    def fetchall(self):
        return []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _RecordingPool:
    def __init__(self):
        self.log: list[str] = []

    def connection(self):
        return _RecordingConn(self.log)


def _statement_count(sql: str) -> int:
    return len([part for part in re.split(r";", sql) if part.strip()])


def test_schema_is_one_statement_per_execute():
    pool = _RecordingPool()
    ThreadRepository(pool).ensure_schema()
    assert len(pool.log) == len(SCHEMA_STATEMENTS) == 2
    assert all(_statement_count(sql) == 1 for sql in pool.log)


def test_no_multi_statement_sql_anywhere_in_repository():
    pool = _RecordingPool()
    repo = ThreadRepository(pool)
    repo.ensure_schema()
    repo.touch("t")
    repo.get("t")
    repo.set_title("t", "Title", generated=True)
    repo.list_recent(search="x")
    repo.delete("t")
    repo.untitled_checkpoint_threads()
    assert all(_statement_count(sql) == 1 for sql in pool.log)
    assert not hasattr(thread_repository, "SCHEMA_SQL")
