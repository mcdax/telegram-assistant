"""Concrete Telethon-backed TelegramClient.

This is a thin adapter: translate Telethon events to our Message / IncomingMessage /
DraftUpdate types, and map our API methods onto Telethon calls.
"""
from __future__ import annotations

import logging
from datetime import timezone
from pathlib import Path
from typing import Awaitable, Callable

from telethon import TelegramClient as _Telethon
from telethon import events as _events
from telethon.tl import types as _types
from telethon.tl.functions.messages import SaveDraftRequest
from telethon.utils import get_display_name, get_peer_id

from .events import Attachment, DraftUpdate, IncomingMessage, Message, MessageEdited, OutgoingMessage
from .telegram_client import MediaChangedError

log = logging.getLogger(__name__)

OnIncoming = Callable[[IncomingMessage], Awaitable[None]]
OnOutgoing = Callable[[OutgoingMessage], Awaitable[None]]
OnEdited = Callable[[MessageEdited], Awaitable[None]]
OnDraft = Callable[[DraftUpdate], Awaitable[None]]


class TelethonTelegramClient:
    def __init__(
        self,
        *,
        api_id: int,
        api_hash: str,
        session: str,
        on_incoming: OnIncoming,
        on_outgoing: OnOutgoing,
        on_edited: OnEdited,
        on_draft: OnDraft,
    ) -> None:
        self._client = _Telethon(session, api_id, api_hash)
        self._on_incoming = on_incoming
        self._on_outgoing = on_outgoing
        self._on_edited = on_edited
        self._on_draft = on_draft

    async def connect(self) -> None:
        log.info("starting Telethon client (interactive login on first run)")
        await self._client.start()  # interactive login on first run
        me = await self._client.get_me()
        log.info(
            "logged in as id=%s username=%s phone=%s",
            getattr(me, "id", None), getattr(me, "username", None), getattr(me, "phone", None),
        )

        @self._client.on(_events.NewMessage(incoming=True))
        async def _(event):
            msg = await self._to_message(event)
            log.debug(
                "telethon NewMessage incoming chat=%s sender=%s id=%s text_len=%d",
                msg.chat_id, msg.sender, msg.message_id, len(msg.text),
            )
            await self._on_incoming(IncomingMessage(msg))

        @self._client.on(_events.NewMessage(outgoing=True))
        async def _out(event):
            msg = await self._to_message(event)
            log.debug(
                "telethon NewMessage outgoing chat=%s sender=%s id=%s text_len=%d",
                msg.chat_id, msg.sender, msg.message_id, len(msg.text),
            )
            await self._on_outgoing(OutgoingMessage(msg))

        @self._client.on(_events.MessageEdited(incoming=True))
        async def _edit(event):
            msg = await self._to_message(event)
            log.debug(
                "telethon MessageEdited incoming chat=%s sender=%s id=%s text_len=%d",
                msg.chat_id, msg.sender, msg.message_id, len(msg.text),
            )
            await self._on_edited(MessageEdited(msg))

        @self._client.on(_events.Raw())
        async def _raw(update):
            # Detect UpdateDraftMessage.
            if type(update).__name__ == "UpdateDraftMessage":
                try:
                    chat_id = self._peer_to_chat_id(update.peer)
                    text = getattr(update.draft, "message", "") or ""
                    log.debug(
                        "telethon UpdateDraftMessage chat=%s text_len=%d", chat_id, len(text)
                    )
                    await self._on_draft(DraftUpdate(chat_id=chat_id, text=text))
                except Exception as e:
                    log.warning("failed to translate draft update: %s", e)

    async def disconnect(self) -> None:
        log.info("disconnecting Telethon client")
        await self._client.disconnect()

    async def send_message(
        self,
        chat_id: int,
        text: str | None = None,
        reply_to: int | None = None,
        files: list[Path] | None = None,
    ) -> None:
        log.debug(
            "send_message chat=%s files=%d has_text=%s reply_to=%s",
            chat_id, len(files or []), text is not None, reply_to,
        )
        if files:
            await self._client.send_file(
                chat_id, file=[str(p) for p in files], caption=text or None, reply_to=reply_to
            )
        elif text is not None:
            await self._client.send_message(chat_id, text, reply_to=reply_to)

    async def write_draft(self, chat_id: int, text: str) -> None:
        log.debug("telethon SaveDraftRequest chat=%s text_len=%d", chat_id, len(text))
        peer = await self._client.get_input_entity(chat_id)
        await self._client(SaveDraftRequest(peer=peer, message=text))

    async def edit_message(self, chat_id: int, message_id: int, text: str) -> None:
        log.debug(
            "telethon edit_message chat=%s id=%s text_len=%d",
            chat_id, message_id, len(text),
        )
        await self._client.edit_message(chat_id, message_id, text)

    async def fetch_history(self, chat_id: int, n: int) -> list[Message]:
        out: list[Message] = []
        sender_names: dict[int, tuple[str, str | None]] = {}
        async for m in self._client.iter_messages(chat_id, limit=n):
            if m.sender_id is not None and m.sender_id in sender_names:
                sender_name, sender_username = sender_names[m.sender_id]
            else:
                sender_name, sender_username = await _sender_identity(m)
                if m.sender_id is not None:
                    sender_names[m.sender_id] = (sender_name, sender_username)
            message_type, attachment = _describe_media(m)
            out.append(
                Message(
                    chat_id=chat_id,
                    message_id=m.id,
                    sender=sender_name,
                    sender_username=sender_username,
                    sender_id=int(m.sender_id) if m.sender_id is not None else None,
                    timestamp=m.date.astimezone(timezone.utc),
                    text=m.message or "",
                    outgoing=bool(m.out),
                    message_type=message_type,
                    attachment=attachment,
                    reply_to_message_id=getattr(m.reply_to, "reply_to_msg_id", None),
                )
            )
        out.reverse()
        return out

    async def download_media(self, message_id: int, chat_id: int, dest_dir: Path) -> Path:
        messages = await self._client.get_messages(chat_id, ids=message_id)
        dest_dir.mkdir(parents=True, exist_ok=True)
        path = await self._client.download_media(messages, file=str(dest_dir) + "/")
        return Path(path)

    async def download_image(
        self,
        message_id: int,
        chat_id: int,
        *,
        expected: Attachment | None = None,
        max_bytes: int,
    ) -> bytes:
        message = await self._client.get_messages(chat_id, ids=message_id)
        # The message was fetched again: make sure it is still the file the
        # caller saw, then pick exactly one still image of known size.
        check_media_unchanged(message, expected)
        thumb, size = plan_image_download(message, max_bytes)

        def guard(received: int, _total: int | None) -> None:
            # Telegram's size fields are only announcements; stop as soon as
            # more arrives than allowed.
            if received > max_bytes:
                raise MediaChangedError(f"download exceeds the limit ({received} bytes)")

        # file=bytes: into memory, nothing touches the disk. ``thumb`` names
        # the chosen photo variant; without it Telethon would take the largest
        # entry of sizes + video_sizes, which can be an MP4.
        data = await self._client.download_media(
            message, file=bytes, thumb=thumb, progress_callback=guard,
        )
        if not isinstance(data, bytes) or not data:
            raise MediaChangedError("message has no downloadable image")
        if len(data) > max_bytes:
            raise MediaChangedError(f"image too large ({len(data)} bytes, announced {size})")
        return data

    async def get_chat_name(self, chat_id: int) -> str | None:
        # chat_id is Telethon's "marked" peer id (users > 0, basic groups
        # -id, channels/supergroups -100…), which get_entity accepts as-is.
        try:
            entity = await self._client.get_entity(chat_id)
        except Exception as e:
            log.debug("get_chat_name chat=%s unresolved: %s", chat_id, e)
            return None
        return get_display_name(entity) or None

    async def _to_message(self, event) -> Message:
        sender_name, sender_username = await _sender_identity(event)
        message_type, attachment = _describe_media(event.message)
        return Message(
            chat_id=event.chat_id,
            message_id=event.message.id,
            sender=sender_name,
            sender_username=sender_username,
            sender_id=int(event.sender_id) if event.sender_id is not None else None,
            timestamp=event.message.date.astimezone(timezone.utc),
            text=event.message.message or "",
            outgoing=bool(event.message.out),
            message_type=message_type,
            attachment=attachment,
            reply_to_message_id=getattr(event.message.reply_to, "reply_to_msg_id", None),
        )

    @staticmethod
    def _peer_to_chat_id(peer) -> int:
        return get_peer_id(peer)


async def _sender_identity(source) -> tuple[str, str | None]:
    """Keep display name / channel title and username as separate fields.

    Telethon usually includes sender entities with history; resolve a missing
    entity on demand. A lookup failure must not lose the message itself.
    """
    sender = source.sender
    if sender is None:
        try:
            sender = await source.get_sender()
        except Exception as exc:
            log.debug("sender name unresolved id=%s: %s", source.sender_id, exc)
    name = get_display_name(sender).strip()
    username = getattr(sender, "username", None) or None
    return name or str(username or source.sender_id or "unknown"), username


_IMAGE_DOCUMENT_MIMES = frozenset({"image/jpeg", "image/png", "image/webp", "image/heic"})


def _variant_bytes(variant) -> int | None:
    """Bytes of a *still* photo variant whose size Telegram states, else None.

    Not counted: the stripped blur preview, vector outlines, empty sizes and
    ``VideoSize`` (animated variants, an MP4 rather than a picture).
    """
    if isinstance(variant, _types.PhotoSizeProgressive):
        size = max(variant.sizes, default=0)
    elif isinstance(variant, _types.PhotoSize):
        size = variant.size
    elif isinstance(variant, _types.PhotoCachedSize):
        size = len(variant.bytes or b"")
    else:
        return None
    return int(size) if isinstance(size, int) and size > 0 else None


def _photo_size(photo) -> int | None:
    """Bytes of the largest still variant of known size, if any."""
    sizes = [n for n in map(_variant_bytes, getattr(photo, "sizes", None) or []) if n]
    return max(sizes, default=None)


def select_photo_variant(photo, max_bytes: int):
    """The largest still variant of known size within ``max_bytes``, as
    ``(variant, bytes)``. Raises ``MediaChangedError`` if there is none.

    The variant is later named to Telethon by its ``type`` letter, which
    Telethon looks up in ``sizes + video_sizes``; a letter that occurs twice
    there would be ambiguous and is refused.
    """
    sizes = list(getattr(photo, "sizes", None) or [])
    best, best_bytes = None, 0
    for variant in sizes:
        n = _variant_bytes(variant)
        if n is not None and best_bytes < n <= max_bytes:
            best, best_bytes = variant, n
    if best is None:
        raise MediaChangedError("no photo variant of known size within the limit")
    everything = sizes + list(getattr(photo, "video_sizes", None) or [])
    kind = getattr(best, "type", None)
    if not kind or sum(1 for v in everything if getattr(v, "type", None) == kind) != 1:
        raise MediaChangedError("photo variant cannot be addressed unambiguously")
    return best, best_bytes


def plan_image_download(message, max_bytes: int) -> tuple[str | None, int]:
    """What exactly to download from ``message``: ``(thumb, bytes)``.

    Photos: the ``type`` of the variant from ``select_photo_variant`` (passed
    to Telethon as ``thumb``). Image documents: ``None`` (the file itself).
    Anything else, an unknown size or a size above ``max_bytes`` raises
    ``MediaChangedError``; nothing is downloaded on the off chance.
    """
    _, current = _describe_media(message)
    if current is None or not current.image:
        raise MediaChangedError("message carries no describable image")
    if current.type == "photo":
        variant, size = select_photo_variant(message.media.photo, max_bytes)
        return variant.type, size
    if current.size is None:
        raise MediaChangedError("image size unknown")
    if current.size > max_bytes:
        raise MediaChangedError(f"media too large ({current.size} bytes)")
    return None, current.size


def check_media_unchanged(message, expected: Attachment | None) -> None:
    """Raise ``MediaChangedError`` unless ``message`` (just fetched again)
    still carries ``expected``.

    Between reading the history and downloading, a message can be deleted or
    its attachment replaced by an edit. Without this check the new file would
    be downloaded, sent on and cached under the old file's id. The size limit
    is applied to the current file separately (``plan_image_download``).
    """
    if message is None:
        raise MediaChangedError("message no longer exists")
    _, current = _describe_media(message)
    if current is None:
        raise MediaChangedError("message has no media any more")
    if expected is not None:
        seen = (expected.type, expected.media_id, expected.image, expected.size)
        now = (current.type, current.media_id, current.image, current.size)
        if seen != now:
            raise MediaChangedError("attachment was replaced")


def _describe_media(message) -> tuple[str, Attachment | None]:
    """Classify a Telethon Message's media as (message_type, Attachment | None).

    Keeps the mapping narrow: we only care about distinguishing the broad
    categories an LLM can reason about (photo vs voice vs sticker vs file
    vs embedded weblink). Unknown media become "media" with a generic
    description so the model at least knows something was attached.
    """
    media = getattr(message, "media", None)
    if media is None:
        return "text", None

    media_type = type(media).__name__

    if media_type == "MessageMediaPhoto":
        photo = getattr(media, "photo", None)
        photo_id = getattr(photo, "id", None)
        return "photo", Attachment(
            type="photo", description="photo", url=None,
            media_id=f"photo:{photo_id}" if photo_id else None,
            # No photo object = expired/self-destructed: nothing to download.
            image=photo_id is not None,
            size=_photo_size(photo),
        )

    if media_type == "MessageMediaDocument":
        doc = getattr(media, "document", None)
        attrs = list(getattr(doc, "attributes", []) or []) if doc else []
        attr_names = {type(a).__name__ for a in attrs}

        if "DocumentAttributeAudio" in attr_names:
            audio = next(a for a in attrs if type(a).__name__ == "DocumentAttributeAudio")
            duration = int(getattr(audio, "duration", 0) or 0)
            if getattr(audio, "voice", False):
                return "voice", Attachment("voice", f"voice {duration}s", None)
            return "audio", Attachment("audio", f"audio {duration}s", None)

        if "DocumentAttributeVideo" in attr_names:
            vid = next(a for a in attrs if type(a).__name__ == "DocumentAttributeVideo")
            duration = int(getattr(vid, "duration", 0) or 0)
            w = int(getattr(vid, "w", 0) or 0)
            h = int(getattr(vid, "h", 0) or 0)
            return "video", Attachment("video", f"video {duration}s {w}x{h}", None)

        if "DocumentAttributeSticker" in attr_names:
            stk = next(a for a in attrs if type(a).__name__ == "DocumentAttributeSticker")
            alt = getattr(stk, "alt", "") or ""
            return "sticker", Attachment("sticker", f"sticker {alt}".strip(), None)

        filename = next(
            (getattr(a, "file_name", None) for a in attrs if hasattr(a, "file_name")),
            None,
        ) or "file"
        doc_id = getattr(doc, "id", None)
        mime = getattr(doc, "mime_type", None) or ""
        size = int(getattr(doc, "size", 0) or 0)
        # Pictures sent "as file". The size travels along so the image
        # describer can skip large files without downloading them
        # ([image_descriptions] max_bytes).
        is_image = doc_id is not None and mime in _IMAGE_DOCUMENT_MIMES and size > 0
        return "document", Attachment(
            "document", f"document: {filename}", None,
            media_id=f"doc:{doc_id}" if doc_id else None,
            image=is_image,
            size=size or None,
        )

    if media_type == "MessageMediaWebPage":
        page = getattr(media, "webpage", None)
        url = getattr(page, "url", None) if page else None
        title = getattr(page, "title", None) if page else None
        desc = f"link: {title}" if title else "link"
        return "weblink", Attachment("weblink", desc, url)

    if media_type == "MessageMediaContact":
        return "contact", Attachment("contact", "contact", None)

    if media_type == "MessageMediaGeo":
        return "location", Attachment("location", "location", None)

    if media_type == "MessageMediaPoll":
        return "poll", Attachment("poll", "poll", None)

    # fall-through for anything else (MessageMediaInvoice, MessageMediaDice, ...)
    friendly = media_type.removeprefix("MessageMedia").lower() or "media"
    return friendly, Attachment(friendly, friendly, None)
