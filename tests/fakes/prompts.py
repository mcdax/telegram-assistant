"""Helpers to take apart prompts built with untrusted.fence_history."""
from __future__ import annotations

import json
from typing import Any

from telegram_assistant.untrusted import NOTICE, TAG

OPEN, CLOSE = f"<{TAG}>\n", f"\n</{TAG}>"


def fenced(text: str) -> str:
    """Content of the untrusted block; asserts there is exactly one, and that
    the notice stands directly in front of it."""
    assert text.count(OPEN) == 1 and text.count(CLOSE) == 1, text
    before, rest = text.split(OPEN)
    assert before.endswith(NOTICE + "\n"), before
    return rest.split(CLOSE)[0]


def fenced_json(text: str) -> dict[str, Any]:
    return json.loads(fenced(text))


def outside(text: str) -> tuple[str, str]:
    """(text before the notice, text after the closing tag)."""
    before, rest = text.split(NOTICE)
    return before, rest.split(CLOSE, 1)[1]
