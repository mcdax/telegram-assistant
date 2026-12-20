"""Telegram client protocol. Concrete implementation is in telethon_client.py."""
from __future__ import annotations

from pathlib import Path
from typing import Protocol

from .events import Attachment, Message


class MediaChangedError(Exception):
    """The message no longer carries the expected file (deleted, attachment
    replaced) or the file is larger than allowed. Nothing was downloaded."""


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

    async def download_media(
        self,
        message_id: int,
        chat_id: int,
        dest_dir: Path,
        *,
        expected: Attachment | None = None,
        max_bytes: int | None = None,
    ) -> Path:
        """Download the message's media into ``dest_dir``.

        The message is fetched again for this. With ``expected`` the fetched
        message must still carry that very attachment (same type, file id,
        image flag and size); with ``max_bytes`` its reported size must not
        exceed the limit. Otherwise ``MediaChangedError`` is raised before
        any byte is downloaded.
        """
        ...

    async def get_chat_name(self, chat_id: int) -> str | None:
        """Display name of a user/group, or None if it can't be resolved."""
        ...

    async def connect(self) -> None: ...
    async def disconnect(self) -> None: ...
