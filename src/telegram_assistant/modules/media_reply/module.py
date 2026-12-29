"""Media-reply module. Matches URL regexes in incoming messages, downloads, replies.

Per-chat toggling happens via the settings menu (``toggles()``).
The config's ``chats`` list seeds the initial whitelist; the runtime truth
lives in state.toml under ``[media_reply.auto_media]``.

Download and reply run as a module-owned job. The event bus cancels a
module's running handler when the next message arrives in the same chat;
a follow-up message ("look at this!") must not kill a running upload, so
the handler only waits on the job through ``asyncio.shield``. A failed
send is retried once; every failure is logged.
"""
from __future__ import annotations

import asyncio
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from telegram_assistant.events import IncomingMessage
from telegram_assistant.markers import Marker
from telegram_assistant.module import ModuleContext
from telegram_assistant.toggles import Toggle, chat_ids

from .backends import DownloadBackend, DownloadError, get_backend


_AUTO_MEDIA_BUCKET = "auto_media"
_SEND_ATTEMPTS = 2


@dataclass
class Handler:
    name: str
    pattern: re.Pattern[str]
    backend: DownloadBackend


class MediaReplyModule:
    name = "media_reply"

    _backend_override: DownloadBackend | None = None  # test hook
    _retry_delay_s: float = 5.0  # pause before the second send attempt

    def __init__(self) -> None:
        self._ctx: ModuleContext | None = None
        self._handlers: list[Handler] = []
        self._chats_seed: set[int] = set()
        self._jobs: set[asyncio.Task[None]] = set()

    async def init(self, ctx: ModuleContext) -> None:
        self._ctx = ctx
        cfg = ctx.config
        self._chats_seed = {int(c) for c in cfg.get("chats", [])}
        timeout_s = int(cfg.get("download_timeout_s", 60))
        self._handlers = []
        for h in cfg.get("handlers", []):
            backend: DownloadBackend = (
                MediaReplyModule._backend_override
                if MediaReplyModule._backend_override is not None
                else get_backend(h["backend"], timeout_s=timeout_s)
            )
            self._handlers.append(
                Handler(
                    name=h["name"],
                    pattern=re.compile(h["pattern"]),
                    backend=backend,
                )
            )

    async def shutdown(self) -> None:
        jobs = list(self._jobs)
        for job in jobs:
            job.cancel()
        if jobs:
            await asyncio.gather(*jobs, return_exceptions=True)

    def markers(self) -> list[Marker]:
        return []

    def toggles(self) -> list[Toggle]:
        assert self._ctx is not None
        state = self._ctx.state
        return [
            Toggle(
                module=self.name,
                bucket=_AUTO_MEDIA_BUCKET,
                label="Medien-Antworten",
                is_on=self._auto_on,
                set=lambda chat_id, on: state.set(_AUTO_MEDIA_BUCKET, str(chat_id), on),
                chats=lambda: chat_ids(state.keys(_AUTO_MEDIA_BUCKET)) | self._chats_seed,
            ),
        ]

    async def on_incoming_message(self, event: IncomingMessage) -> None:
        assert self._ctx is not None
        msg = event.message
        if not self._auto_on(msg.chat_id):
            self._ctx.log.debug(
                "skip incoming chat=%s: media_reply not enabled", msg.chat_id
            )
            return
        match_url: str | None = None
        picked: Handler | None = None
        for h in self._handlers:
            m = h.pattern.search(msg.text)
            if m:
                match_url = m.group(0)
                picked = h
                break
        if picked is None or match_url is None:
            self._ctx.log.debug(
                "no URL handler matched incoming in chat=%s", msg.chat_id
            )
            return

        self._ctx.log.debug(
            "handler=%s matched url=%s chat=%s", picked.name, match_url, msg.chat_id
        )
        job = asyncio.create_task(
            self._download_and_reply(picked, match_url, msg.chat_id, msg.message_id)
        )
        self._jobs.add(job)
        job.add_done_callback(self._jobs.discard)
        # shield: a new message in this chat cancels only this wait, not the job.
        await asyncio.shield(job)

    async def _download_and_reply(
        self, picked: Handler, url: str, chat_id: int, message_id: int
    ) -> None:
        assert self._ctx is not None
        log = self._ctx.log
        try:
            with tempfile.TemporaryDirectory(prefix="tga-media-") as td:
                log.debug("download starting handler=%s url=%s", picked.name, url)
                try:
                    file_path = await picked.backend.download(url, Path(td))
                except DownloadError as e:
                    log.warning("download failed (%s): %s", picked.name, e)
                    return
                size = file_path.stat().st_size if file_path.exists() else -1
                log.debug(
                    "download complete file=%s bytes=%d — sending reply", file_path.name, size
                )
                for attempt in range(1, _SEND_ATTEMPTS + 1):
                    try:
                        await self._ctx.tg.send_message(
                            chat_id=chat_id, reply_to=message_id, files=[file_path]
                        )
                    except Exception as e:  # noqa: BLE001 — any upload error: retry once, then log
                        if attempt < _SEND_ATTEMPTS:
                            log.warning(
                                "send failed chat=%s url=%s (attempt %d/%d), retrying: %r",
                                chat_id, url, attempt, _SEND_ATTEMPTS, e,
                            )
                            await asyncio.sleep(self._retry_delay_s)
                            continue
                        log.error(
                            "send failed chat=%s url=%s after %d attempts: %r",
                            chat_id, url, _SEND_ATTEMPTS, e,
                        )
                        return
                    log.info(
                        "reply sent chat=%s file=%s bytes=%d", chat_id, file_path.name, size
                    )
                    return
        except asyncio.CancelledError:
            log.warning("media reply cancelled chat=%s url=%s (shutdown)", chat_id, url)
            raise
        except Exception:
            log.exception("media reply failed chat=%s url=%s", chat_id, url)

    def _auto_on(self, chat_id: int) -> bool:
        assert self._ctx is not None
        override = self._ctx.state.get(_AUTO_MEDIA_BUCKET, str(chat_id), default=None)
        if override is not None:
            return bool(override)
        return chat_id in self._chats_seed
