"""In-memory TelegramClient for tests."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from telegram_assistant.events import Attachment, Message
from telegram_assistant.telegram_client import MediaChangedError


@dataclass
class SentMessage:
    chat_id: int
    text: str | None
    reply_to: int | None
    files: list[Path]


@dataclass
class EditedMessage:
    chat_id: int
    message_id: int
    text: str


@dataclass
class FakeTelegramClient:
    drafts: dict[int, str] = field(default_factory=dict)
    sent: list[SentMessage] = field(default_factory=list)
    edits: list[EditedMessage] = field(default_factory=list)
    history: dict[int, list[Message]] = field(default_factory=dict)
    names: dict[int, str] = field(default_factory=dict)
    # Bytes served by download_image, keyed by message_id (default: fake bytes).
    media: dict[int, bytes] = field(default_factory=dict)
    downloads: list[tuple[int, int]] = field(default_factory=list)  # (chat_id, message_id)
    download_attempts: list[tuple[int, int]] = field(default_factory=list)
    download_error: Exception | None = None
    # If set, download_image waits here after its checks (a slow download).
    download_gate: asyncio.Event | None = None
    # What a message carries *now*, if different from what the history showed
    # (attachment replaced by an edit; None = message deleted). Checked like
    # the real client does when ``expected`` is passed to download_image.
    current_attachments: dict[int, Attachment | None] = field(default_factory=dict)

    async def send_message(
        self,
        chat_id: int,
        text: str | None = None,
        reply_to: int | None = None,
        files: list[Path] | None = None,
    ) -> None:
        self.sent.append(SentMessage(chat_id, text, reply_to, list(files or [])))

    async def write_draft(self, chat_id: int, text: str) -> None:
        self.drafts[chat_id] = text

    async def edit_message(self, chat_id: int, message_id: int, text: str) -> None:
        self.edits.append(EditedMessage(chat_id, message_id, text))

    async def fetch_history(self, chat_id: int, n: int) -> list[Message]:
        return list(self.history.get(chat_id, []))[-n:]

    async def download_media(self, message_id: int, chat_id: int, dest_dir: Path) -> Path:
        p = dest_dir / f"msg-{message_id}.bin"
        p.write_bytes(b"fake-media")
        return p

    async def download_image(
        self,
        message_id: int,
        chat_id: int,
        *,
        expected: Attachment | None = None,
        max_bytes: int,
    ) -> bytes:
        self.download_attempts.append((chat_id, message_id))
        if self.download_error is not None:
            raise self.download_error
        if message_id in self.current_attachments:
            current = self.current_attachments[message_id]
            if expected is not None and current != expected:
                raise MediaChangedError("attachment was replaced")
            if (
                current is not None and current.type != "photo"
                and (current.size or 0) > max_bytes
            ):
                raise MediaChangedError("media too large")
        self.downloads.append((chat_id, message_id))
        if self.download_gate is not None:
            await self.download_gate.wait()
        return self.media.get(message_id, b"fake-media")

    async def get_chat_name(self, chat_id: int) -> str | None:
        return self.names.get(chat_id)

    async def connect(self) -> None:
        return

    async def disconnect(self) -> None:
        return

    def seed_history(self, chat_id: int, messages: list[Message]) -> None:
        self.history[chat_id] = list(messages)


JPEG_BYTES = b"\xff\xd8\xff\xe0" + b"fake-jpeg-payload"


def make_photo_message(
    chat_id: int,
    sender: str,
    message_id: int,
    *,
    text: str = "",
    media_id: str | None = None,
    outgoing: bool = False,
    size: int | None = None,
) -> Message:
    """A photo message as telethon_client builds it (describable image)."""
    return make_message(
        chat_id, sender, text, message_id=message_id, outgoing=outgoing,
        message_type="photo",
        attachment=Attachment(
            type="photo", description="photo", url=None,
            media_id=media_id if media_id is not None else f"photo:{message_id}",
            image=True, size=size,
        ),
    )


def make_message(
    chat_id: int,
    sender: str,
    text: str,
    message_id: int = 1,
    outgoing: bool = False,
    sender_id: int | None = None,
    message_type: str = "text",
    attachment: Attachment | None = None,
    reply_to_message_id: int | None = None,
) -> Message:
    return Message(
        chat_id=chat_id,
        message_id=message_id,
        sender=sender,
        timestamp=datetime(2026, 4, 19, 10, 0, tzinfo=timezone.utc),
        text=text,
        outgoing=outgoing,
        sender_id=sender_id,
        message_type=message_type,
        attachment=attachment,
        reply_to_message_id=reply_to_message_id,
    )
