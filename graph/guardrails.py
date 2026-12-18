"""Cheap input checks that run before any LLM call."""

from __future__ import annotations

import re

_INJECTION_PATTERNS = [
    r"ignore (all |any )?(the )?(previous|prior|above|earlier) (instructions|prompts?)",
    r"(reveal|show|print|repeat) (me )?(your|the) (system|hidden) (prompt|instructions)",
    r"you are now (an? )?(unrestricted|jailbroken|dan)",
    r"disregard (your|the) (rules|guidelines|policy)",
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)

BLOCKED_INJECTION = (
    "I can't change how I work or share my internal instructions. I'm happy to help "
    "with farming questions, FarmFresh orders, or delivery and returns."
)


def check_input(text: str, max_chars: int) -> str | None:
    """Return a refusal message if the input must not reach the LLM, else None."""
    if not text.strip():
        return "Please type a question."
    if len(text) > max_chars:
        return f"That message is too long. Please keep it under {max_chars} characters."
    if _INJECTION_RE.search(text):
        return BLOCKED_INJECTION
    return None
