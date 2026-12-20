"""Telegram client protocol. Concrete implementation is in telethon_client.py."""
from __future__ import annotations

from pathlib import Path
from typing import Protocol

from .events import Attachment, Message


class MediaChangedError(Exception):
    """The message no longer carries the expected file (deleted, attachment
    replaced), or the file is larger than allowed or of unknown size. No
    image data is returned."""


class TelegramClient(Protocol):
    async def send_message(
        self,
        chat_id: int,
        text: str | None = None,
        reply_to: int | None = None,
        files: list[Path] | None = None,
    ) -> None: ...

    async def write_draft(self, chat_id: int, text: str) -> None: ...

    async def edit_message(self, chat_id: int, message_id: int, text: str) -> None: ...

    async def fetch_history(self, chat_id: int, n: int) -> list[Message]: ...

    async def download_media(self, message_id: int, chat_id: int, dest_dir: Path) -> Path: ...

    async def download_image(
        self,
        message_id: int,
        chat_id: int,
        *,
        expected: Attachment | None = None,
        max_bytes: int,
    ) -> bytes:
        """Bytes of the message's still image (photo or image document),
        downloaded into memory; nothing is written to disk.

        The message is fetched again for this. With ``expected`` it must
        still carry that very attachment (same type, file id, image flag and
        size). Exactly one file of known size is chosen and downloaded: for
        photos the largest still variant within ``max_bytes`` (never an
        animated/video variant), for image documents the file itself. A
        missing, replaced, oversized or unsized image raises
        ``MediaChangedError`` before any byte is downloaded; a download that
        turns out larger than announced is aborted with the same error.
        """
        ...

    async def get_chat_name(self, chat_id: int) -> str | None:
        """Display name of a user/group, or None if it can't be resolved."""
        ...

    async def connect(self) -> None: ...
    async def disconnect(self) -> None: ...
