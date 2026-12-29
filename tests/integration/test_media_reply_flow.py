from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import aiohttp
import pytest

from telegram_assistant.app import App
from telegram_assistant.events import IncomingMessage
from telegram_assistant.modules.media_reply.module import MediaReplyModule
from tests.fakes.llm import fake_llm
from tests.fakes.telegram import FakeTelegramClient, make_message


class StubBackend:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def download(self, url: str, dest_dir: Path) -> Path:
        self.calls.append(url)
        p = dest_dir / "clip.mp4"
        p.write_bytes(b"video")
        return p


async def test_media_reply_end_to_end(tmp_path: Path):
    backend = StubBackend()
    MediaReplyModule._backend_override = backend  # type: ignore[attr-defined]
    tg = FakeTelegramClient()
    http = aiohttp.ClientSession()
    modules_cfg = {
        "media_reply": {
            "enabled": True,
            "chats": [5],
            "send_as": "reply",
            "download_timeout_s": 5,
            "handlers": [
                {
                    "name": "instagram",
                    "pattern": r"https?://instagram\.com/\S+",
                    "backend": "yt_dlp",
                }
            ],
        }
    }
    app = App(tg=tg, llm=fake_llm(""), http=http, state_path=tmp_path / "state.toml")
    await app.start(modules_cfg)
    await app.inject_incoming(
        IncomingMessage(make_message(5, "alice", "look https://instagram.com/reel/xyz", message_id=11))
    )
    await app.drain()
    assert backend.calls == ["https://instagram.com/reel/xyz"]
    assert len(tg.sent) == 1
    assert tg.sent[0].reply_to == 11
    await app.stop()
    await http.close()
    MediaReplyModule._backend_override = None  # type: ignore[attr-defined]



class GatedTelegramClient(FakeTelegramClient):
    """send_message blocks on a gate (slow upload) and can fail N times."""

    def __init__(self, fail_times: int = 0) -> None:
        super().__init__()
        self.gate: asyncio.Event | None = None
        self.send_started = asyncio.Event()
        self.fail_times = fail_times
        self.attempts = 0

    async def send_message(self, chat_id, text=None, reply_to=None, files=None):
        if files:
            self.attempts += 1
            self.send_started.set()
            if self.gate is not None:
                await self.gate.wait()
            if self.attempts <= self.fail_times:
                raise ConnectionError("upload broke")
        await super().send_message(chat_id, text, reply_to, files)


async def _start(tmp_path: Path, tg: FakeTelegramClient):
    MediaReplyModule._backend_override = StubBackend()  # type: ignore[attr-defined]
    MediaReplyModule._retry_delay_s = 0  # type: ignore[attr-defined]
    http = aiohttp.ClientSession()
    cfg = {
        "media_reply": {
            "enabled": True,
            "chats": [5],
            "handlers": [
                {"name": "instagram", "pattern": r"https?://instagram\.com/\S+", "backend": "yt_dlp"}
            ],
        }
    }
    app = App(tg=tg, llm=fake_llm(""), http=http, state_path=tmp_path / "state.toml")
    await app.start(cfg)
    return app, http


async def _stop(app: App, http: aiohttp.ClientSession) -> None:
    await app.stop()
    await http.close()
    MediaReplyModule._backend_override = None  # type: ignore[attr-defined]
    MediaReplyModule._retry_delay_s = 5.0  # type: ignore[attr-defined]


async def test_followup_message_does_not_cancel_running_upload(tmp_path: Path):
    tg = GatedTelegramClient()
    tg.gate = asyncio.Event()
    app, http = await _start(tmp_path, tg)
    await app.inject_incoming(
        IncomingMessage(make_message(5, "maxi", "https://instagram.com/reel/xyz", message_id=11))
    )
    await asyncio.wait_for(tg.send_started.wait(), 2)
    # Follow-up text while the upload is still running (cancelled the job before).
    await app.inject_incoming(
        IncomingMessage(make_message(5, "maxi", "Kann dein Bot downloaden", message_id=12))
    )
    tg.gate.set()
    for _ in range(50):
        if tg.sent:
            break
        await asyncio.sleep(0.01)
    assert [s.reply_to for s in tg.sent] == [11]
    await _stop(app, http)


async def test_failed_send_is_retried_once(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    tg = GatedTelegramClient(fail_times=1)
    app, http = await _start(tmp_path, tg)
    with caplog.at_level(logging.DEBUG):
        await app.inject_incoming(
            IncomingMessage(make_message(5, "maxi", "https://instagram.com/reel/xyz", message_id=11))
        )
        await app.drain()
    assert tg.attempts == 2
    assert [s.reply_to for s in tg.sent] == [11]
    assert "retrying" in caplog.text
    await _stop(app, http)


async def test_send_failing_twice_is_logged(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    tg = GatedTelegramClient(fail_times=2)
    app, http = await _start(tmp_path, tg)
    with caplog.at_level(logging.DEBUG):
        await app.inject_incoming(
            IncomingMessage(make_message(5, "maxi", "https://instagram.com/reel/xyz", message_id=11))
        )
        await app.drain()
    assert tg.attempts == 2
    assert tg.sent == []
    assert "after 2 attempts" in caplog.text
    await _stop(app, http)
