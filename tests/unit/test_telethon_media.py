"""_describe_media: which attachments are describable images, and their ids."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from telethon.tl import types

from telegram_assistant.telegram_client import MediaChangedError
from telegram_assistant.telethon_client import (
    TelethonTelegramClient,
    _describe_media,
    check_media_unchanged,
)


def _photo(photo):
    media = types.MessageMediaPhoto(photo=photo)
    return _describe_media(SimpleNamespace(media=media))


def _document(mime: str, size: int, attributes) -> tuple:
    doc = SimpleNamespace(id=55, mime_type=mime, size=size, attributes=attributes)
    media = types.MessageMediaDocument(document=None)
    media.document = doc
    return _describe_media(SimpleNamespace(media=media))


def test_photo_has_stable_id_and_is_describable():
    kind, att = _photo(SimpleNamespace(id=987654321))
    assert kind == "photo"
    assert (att.type, att.description, att.media_id, att.image) == (
        "photo", "photo", "photo:987654321", True,
    )


def test_expired_photo_is_not_describable():
    _, att = _photo(None)
    assert att.description == "photo" and att.media_id is None and att.image is False


def test_image_document_is_describable_and_reports_size():
    name = [types.DocumentAttributeFilename(file_name="plan.png")]
    _, att = _document("image/png", 200_000, name)
    assert (att.description, att.media_id, att.image, att.size) == (
        "document: plan.png", "doc:55", True, 200_000,
    )
    # Large files stay marked as images; the size travels along and the
    # describer's max_bytes decides (see test_image_descriptions).
    _, big = _document("image/png", 50 * 1024 * 1024, name)
    assert big.image is True and big.size == 50 * 1024 * 1024
    _, empty = _document("image/png", 0, name)
    assert empty.image is False and empty.size is None
    _, pdf = _document("application/pdf", 1000, [types.DocumentAttributeFilename(file_name="a.pdf")])
    assert pdf.image is False and pdf.media_id == "doc:55"


def test_other_media_are_never_describable():
    for media in (None, types.MessageMediaGeo(geo=None), types.MessageMediaWebPage(webpage=None)):
        _, att = _describe_media(SimpleNamespace(media=media))
        assert att is None or att.image is False
    voice = [types.DocumentAttributeAudio(duration=3, voice=True)]
    _, att = _document("audio/ogg", 1000, voice)
    assert att.type == "voice" and att.image is False
    sticker = [types.DocumentAttributeSticker(alt="😀", stickerset=types.InputStickerSetEmpty())]
    _, att = _document("image/webp", 1000, sticker)
    assert att.type == "sticker" and att.image is False


def test_photo_size_is_the_largest_variant():
    photo = SimpleNamespace(id=1, sizes=[
        types.PhotoStrippedSize(type="i", bytes=b"1234"),
        types.PhotoSize(type="m", w=320, h=320, size=20_000),
        types.PhotoSizeProgressive(type="y", w=1280, h=1280, sizes=[9_000, 40_000, 150_000]),
    ])
    _, att = _photo(photo)
    assert att.size == 150_000
    _, unknown = _photo(SimpleNamespace(id=1))
    assert unknown.size is None and unknown.image is True


# ---------- re-check right before the download ----------

def _photo_message(photo_id: int, size: int):
    photo = SimpleNamespace(id=photo_id, sizes=[types.PhotoSize(type="y", w=1, h=1, size=size)])
    return SimpleNamespace(media=types.MessageMediaPhoto(photo=photo))


def _doc_message(doc_id: int, size: int, mime: str = "image/png"):
    doc = SimpleNamespace(
        id=doc_id, mime_type=mime, size=size,
        attributes=[types.DocumentAttributeFilename(file_name="x.png")],
    )
    media = types.MessageMediaDocument(document=None)
    media.document = doc
    return SimpleNamespace(media=media)


def test_check_accepts_the_unchanged_message():
    message = _photo_message(1, 5000)
    _, seen = _describe_media(message)
    check_media_unchanged(message, seen, 8000)
    check_media_unchanged(message, None, None)


@pytest.mark.parametrize("now", [
    None,                                   # message deleted
    SimpleNamespace(media=None),            # media removed
    _photo_message(2, 5000),                # other photo
    _photo_message(1, 6000),                # same id, other size
    _doc_message(1, 5000),                  # photo replaced by a file
    _doc_message(1, 5000, "application/pdf"),
])
def test_check_rejects_a_replaced_attachment(now):
    _, seen = _describe_media(_photo_message(1, 5000))
    with pytest.raises(MediaChangedError):
        check_media_unchanged(now, seen, 8000)


def test_check_applies_the_size_limit_to_the_current_file():
    with pytest.raises(MediaChangedError, match="too large"):
        check_media_unchanged(_doc_message(1, 9000), None, 8000)
    # Also when the caller's expectation itself is already too large.
    _, seen = _describe_media(_doc_message(1, 9000))
    with pytest.raises(MediaChangedError):
        check_media_unchanged(_doc_message(1, 9000), seen, 8000)


class _FakeTelethon:
    """get_messages returns what the message is *now*; records downloads."""

    def __init__(self, now) -> None:
        self.now = now
        self.downloaded: list = []

    async def get_messages(self, chat_id, ids):
        return self.now

    async def download_media(self, message, file):
        self.downloaded.append(message)
        path = file + "photo.jpg"
        Path(path).write_bytes(b"x")
        return path


def _client(now) -> tuple[TelethonTelegramClient, _FakeTelethon]:
    client = object.__new__(TelethonTelegramClient)
    client._client = _FakeTelethon(now)
    return client, client._client


async def test_download_refuses_a_swapped_attachment_before_downloading(tmp_path):
    """History showed photo 1; by download time the message carries photo 2.
    Nothing may be downloaded, or photo 2 would be cached under photo 1's id."""
    _, seen = _describe_media(_photo_message(1, 5000))
    client, telethon = _client(_photo_message(2, 5000))
    with pytest.raises(MediaChangedError, match="replaced"):
        await client.download_media(7, 42, tmp_path, expected=seen, max_bytes=8000)
    assert telethon.downloaded == [] and list(tmp_path.iterdir()) == []


async def test_download_refuses_an_oversized_replacement(tmp_path):
    client, telethon = _client(_doc_message(3, 50_000_000))
    with pytest.raises(MediaChangedError):
        await client.download_media(7, 42, tmp_path, max_bytes=8_000_000)
    assert telethon.downloaded == []


async def test_download_of_unchanged_message_and_plain_call_still_work(tmp_path):
    message = _photo_message(1, 5000)
    _, seen = _describe_media(message)
    client, telethon = _client(message)
    path = await client.download_media(7, 42, tmp_path, expected=seen, max_bytes=8000)
    assert path.read_bytes() == b"x"
    await client.download_media(7, 42, tmp_path)  # media_reply style: no checks
    assert len(telethon.downloaded) == 2
