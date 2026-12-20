"""Stand-in for image_descriptions.gemini_describe (no network)."""
from __future__ import annotations

import asyncio

import pytest

from telegram_assistant import image_descriptions


class FakeGemini:
    """Records every call; optionally blocks on ``gate`` or raises ``error``."""

    def __init__(self, text: str = "Ein Hund auf einer Wiese.") -> None:
        self.text = text
        self.calls: list[dict] = []
        self.prompts: list[str] = []
        self.gate: asyncio.Event | None = None
        self.error: Exception | None = None
        self.running = 0
        self.max_running = 0

    async def __call__(self, http, *, api_key, model, data, mime_type, timeout_s, prompt) -> str:
        self.calls.append({"api_key": api_key, "model": model, "data": data, "mime_type": mime_type})
        self.prompts.append(prompt)
        self.running += 1
        self.max_running = max(self.max_running, self.running)
        try:
            if self.gate is not None:
                await self.gate.wait()
            else:
                await asyncio.sleep(0)
            if self.error is not None:
                raise self.error
            return self.text
        finally:
            self.running -= 1


def install(monkeypatch: pytest.MonkeyPatch, text: str = "Ein Hund auf einer Wiese.") -> FakeGemini:
    fake = FakeGemini(text)
    monkeypatch.setattr(image_descriptions, "gemini_describe", fake)
    return fake
