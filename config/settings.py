"""Typed application settings, loaded from environment variables and `.env`.

All configuration lives here so the rest of the code never calls `os.getenv`.
Settings are validated once, lazily, through `get_settings()`: importing a
module never fails because a variable is missing, which keeps tests and tools
such as the MCP server importable without a full environment.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Runtime -----------------------------------------------------------
    app_env: Literal["development", "staging", "production"] = "development"
    log_level: str = "INFO"
    log_json: bool = Field(default=False, description="Emit one JSON object per log line.")

    # --- Database (checkpoints, chat threads, pgvector) --------------------
    database_url: str = Field(..., description="postgresql://user:pass@host:5432/db")
    db_pool_min_size: int = 1
    db_pool_max_size: int = 10

    # --- LLM ---------------------------------------------------------------
    llm_provider: Literal["openai_compatible", "ollama"] = "openai_compatible"
    llm_model: str = "openai/gpt-oss-120b"
    router_model: str | None = Field(
        default=None,
        description="Cheaper/faster model for routing and titles. Falls back to llm_model.",
    )
    llm_base_url: str | None = Field(
        default=None, validation_alias=AliasChoices("LLM_BASE_URL", "GROQ_BASE_URL")
    )
    llm_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("LLM_API_KEY", "GROQ_API_KEY")
    )
    ollama_base_url: str = "http://localhost:11434"
    llm_temperature: float = 0.2
    llm_timeout_seconds: float = 60.0
    llm_max_retries: int = 2
    history_window: int = Field(default=12, description="Past messages sent to the LLM.")

    # --- RAG -----------------------------------------------------------------
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    vector_collection: str = "farmfresh_docs"
    retrieval_k: int = 4
    retrieval_max_distance: float | None = Field(
        default=0.8,
        description="Drop chunks whose cosine distance is above this. None keeps all.",
    )
    knowledge_base_dir: Path = PROJECT_ROOT / "data" / "knowledge_base"
    policy_path: Path = PROJECT_ROOT / "data" / "farmfresh_policy.md"

    # --- Tools / orchestrator -------------------------------------------------
    enable_web_search: bool = True
    web_search_max_results: int = 5
    order_tool_transport: Literal["local", "mcp"] = Field(
        default="local",
        description="'mcp' calls the order tool through the FarmFresh MCP server.",
    )
    mcp_server_url: str | None = Field(
        default=None,
        description="Streamable-HTTP URL of the MCP server. Unset = spawn it over stdio.",
    )
    mcp_timeout_seconds: float = 20.0

    # --- Guardrails -----------------------------------------------------------
    max_input_chars: int = 2000
    rate_limit_per_minute: int = 20

    @field_validator("database_url")
    @classmethod
    def _check_database_url(cls, value: str) -> str:
        if not value.startswith(("postgresql://", "postgres://", "postgresql+psycopg://")):
            raise ValueError("DATABASE_URL must be a PostgreSQL URL (postgresql://...)")
        return value

    @property
    def psycopg_url(self) -> str:
        """URL for psycopg (no SQLAlchemy driver suffix)."""
        return self.database_url.replace("postgresql+psycopg://", "postgresql://", 1)

    @property
    def sqlalchemy_url(self) -> str:
        """URL for SQLAlchemy/PGVector, forcing the psycopg 3 driver."""
        url = self.psycopg_url
        if url.startswith("postgres://"):
            url = "postgresql://" + url[len("postgres://") :]
        return url.replace("postgresql://", "postgresql+psycopg://", 1)

    @property
    def effective_router_model(self) -> str:
        return self.router_model or self.llm_model


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
