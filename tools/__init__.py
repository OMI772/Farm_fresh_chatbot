"""Tools the orchestrator routes to. Each returns a `ToolResult` and never raises."""

from tools.base import ToolResult
from tools.registry import ToolRegistry, default_registry

__all__ = ["ToolRegistry", "ToolResult", "default_registry"]
