"""Test defaults: no real database, LLM or network is touched by the unit tests."""

import os

os.environ.setdefault("DATABASE_URL", "postgresql://test:test@localhost:5432/test")
os.environ.setdefault("LLM_API_KEY", "test-key")
os.environ.setdefault("ENABLE_WEB_SEARCH", "true")
