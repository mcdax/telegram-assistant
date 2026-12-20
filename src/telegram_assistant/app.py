"""Application glue.

Routing:
- DraftUpdate with a matching marker → winning module's on_draft_update.
- DraftUpdate with no matching marker → broadcast to every module's
  on_plain_draft_update (for features like pre-send autofix).
- IncomingMessage → broadcast to every module's on_incoming_message.
- OutgoingMessage → broadcast to every module's on_outgoing_message
  (for post-send features like autofixsent).
- Bot API callback_query (inline buttons in the agent bot chat) → polled
  only by settings_menu, which offers each query to every module's
  on_bot_callback first (e.g. meme's preview buttons).

Also owns the shared ImageDescriber (image_descriptions.py), handed to
modules through AppServices.image_describer().
"""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

import aiohttp

from . import image_descriptions as _images
from .event_bus import EventBus
from .events import DraftUpdate, IncomingMessage, MessageEdited, OutgoingMessage
from .image_descriptions import ImageDescriber
from .llm import LLMFactory
from .loop_protection import LoopProtection
from .markers import MarkerRegistry
from .module import BotCallbackHandler, BotMessageHandler, Module, ModuleContext
from .module_loader import ModuleLoader
from .state import RuntimeState
from .telegram_client import TelegramClient
from .toggles import Toggle

log = logging.getLogger(__name__)


class App:
    def __init__(
        self,
        *,
        tg: TelegramClient,
        llm: LLMFactory,
        http: aiohttp.ClientSession,
        state_path: Path,
        image_descriptions: dict[str, Any] | None = None,
    ) -> None:
        self._tg = tg
        self._llm = llm
        self._http = http
        self._state = RuntimeState(state_path)
        self._bus = EventBus()
        self._registry = MarkerRegistry()
        self._loop_protect = LoopProtection()
        self._modules: list[Module] = []
        self._modules_cfg: dict[str, dict[str, Any]] = {}
        # Raw [image_descriptions] config. Opt-in: the service only starts
        # with ``enabled = true`` in it; None/{} keep it off.
        self._image_cfg = image_descriptions
        # Per-chat opt-out, written by the settings menu.
        self._image_state = self._state.for_module(_images.STATE_MODULE)
        self._state_dir = state_path.parent
        self._image_describer: ImageDescriber | None = None

    async def start(self, modules_cfg: dict[str, dict[str, Any]]) -> None:
        self._modules_cfg = modules_cfg
        if self._image_cfg is not None and self._image_describer is None:
            # Uses the unwrapped client: it only downloads media.
            self._image_describer = ImageDescriber.create(
                self._image_cfg, tg=self._tg, http=self._http, data_dir=self._state_dir,
                chat_enabled=lambda chat_id: _images.chat_enabled(self._image_state, chat_id),
            )
        services = _Services(self)

        def make_ctx(module_name: str, config: dict[str, Any]) -> ModuleContext:
            return ModuleContext(
                tg=_LoopProtectingClient(self._tg, self._loop_protect),
                llm=self._llm,
                http=self._http,
                config=config,
                state=self._state.for_module(module_name),
                log=logging.getLogger(f"module.{module_name}"),
                services=services,
            )

        self._modules = await ModuleLoader().load(modules_cfg, self._registry, make_ctx)

        for m in self._modules:
            if hasattr(m, "on_incoming_message"):
                self._bus.subscribe("incoming", m.name, m.on_incoming_message)
            if hasattr(m, "on_message_edited"):
                self._bus.subscribe("edited", m.name, m.on_message_edited)
            if hasattr(m, "on_outgoing_message"):
                self._bus.subscribe("outgoing", m.name, m.on_outgoing_message)
            if hasattr(m, "on_draft_update"):
                async def _draft_handler(payload, _m=m):
                    ev, mt = payload
                    await _m.on_draft_update(ev, mt)
                self._bus.subscribe("draft", m.name, _draft_handler)
            if hasattr(m, "on_plain_draft_update"):
                self._bus.subscribe("plain_draft", m.name, m.on_plain_draft_update)

    async def stop(self) -> None:
        for m in self._modules:
            await m.shutdown()
        if self._image_describer is not None:
            await self._image_describer.close()
            self._image_describer = None

    async def inject_incoming(self, event: IncomingMessage) -> None:
        msg = event.message
        log.debug(
            "inject_incoming chat=%s sender=%s outgoing=%s text=%r",
            msg.chat_id, msg.sender, msg.outgoing, _truncate(msg.text),
        )
        for m in self._modules:
            await self._bus.dispatch(
                "incoming", m.name, chat_id=msg.chat_id, payload=event
            )

    async def inject_draft_update(self, event: DraftUpdate) -> None:
        log.debug(
            "inject_draft_update chat=%s text=%r",
            event.chat_id, _truncate(event.text),
        )
        if self._loop_protect.is_our_write(event.chat_id, event.text):
            log.debug("draft update matches our last write for chat=%s — ignored", event.chat_id)
            return
        match = self._registry.resolve(event.text)
        # Optional debounce cancellation hook: switching to another marker
        # must not leave the previous module's timer armed.
        for m in self._modules:
            if (match is None or m.name != match.module) and hasattr(m, "on_marker_lost"):
                await m.on_marker_lost(event)
        if match is not None:
            log.debug(
                "marker resolved: module=%s name=%s remainder=%r",
                match.module, match.marker.name, _truncate(match.remainder),
            )
            await self._bus.dispatch(
                "draft", match.module, chat_id=event.chat_id, payload=(event, match),
            )
            return
        log.debug("no marker matched — broadcasting to plain_draft subscribers")
        for m in self._modules:
            await self._bus.dispatch(
                "plain_draft", m.name, chat_id=event.chat_id, payload=event
            )

    async def inject_outgoing(self, event: OutgoingMessage) -> None:
        msg = event.message
        log.debug(
            "inject_outgoing chat=%s sender=%s id=%s text=%r",
            msg.chat_id, msg.sender, msg.message_id, _truncate(msg.text),
        )
        for m in self._modules:
            await self._bus.dispatch(
                "outgoing", m.name, chat_id=msg.chat_id, payload=event
            )

    async def inject_edited(self, event: MessageEdited) -> None:
        msg = event.message
        log.debug(
            "inject_edited chat=%s sender=%s id=%s text=%r",
            msg.chat_id, msg.sender, msg.message_id, _truncate(msg.text),
        )
        for m in self._modules:
            await self._bus.dispatch(
                "edited", m.name, chat_id=msg.chat_id, payload=event
            )

    async def drain(self) -> None:
        await self._bus.drain()

    async def run(self, modules_cfg: dict[str, dict[str, Any]]) -> None:
        """Drive the bus from external client events until cancelled.

        When used with a real TelethonTelegramClient, `tg` is expected to
        have been constructed with on_incoming/on_draft pointing at
        self.inject_incoming / self.inject_draft_update.
        """
        await self.start(modules_cfg)
        await self._tg.connect()
        try:
            await asyncio.Event().wait()
        finally:
            await self._tg.disconnect()
            await self.stop()


def _truncate(text: str, limit: int = 120) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "…"


class _Services:
    """AppServices implementation handed to every module via ModuleContext."""

    def __init__(self, app: App) -> None:
        self._app = app

    def toggles(self) -> list[Toggle]:
        out: list[Toggle] = []
        for m in self._app._modules:
            if hasattr(m, "toggles"):
                out.extend(m.toggles())
        if self._app._image_describer is not None:
            # Only while the service runs: nothing to switch off otherwise.
            out.append(_images.chat_toggle(
                self._app._image_state,
                on_switched_off=self._app._image_describer.chat_switched_off,
            ))
        return out

    def module_config(self, name: str) -> dict[str, Any]:
        return dict(self._app._modules_cfg.get(name) or {})

    def bot_callback_handlers(self) -> list[BotCallbackHandler]:
        return [m.on_bot_callback for m in self._app._modules if hasattr(m, "on_bot_callback")]

    def bot_message_handlers(self) -> list[BotMessageHandler]:
        return [m.on_bot_message for m in self._app._modules if hasattr(m, "on_bot_message")]

    def image_describer(self) -> ImageDescriber | None:
        return self._app._image_describer


class _LoopProtectingClient:
    """Wraps a TelegramClient to record our own draft writes for loop protection."""

    def __init__(self, inner: TelegramClient, lp: LoopProtection) -> None:
        self._inner = inner
        self._lp = lp

    async def write_draft(self, chat_id: int, text: str) -> None:
        log.debug("write_draft chat=%s text=%r", chat_id, _truncate(text))
        self._lp.record(chat_id, text)
        await self._inner.write_draft(chat_id, text)

    def __getattr__(self, name: str):
        return getattr(self._inner, name)
