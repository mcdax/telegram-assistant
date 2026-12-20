"""_describe_media: which attachments are describable images, and their ids."""
from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from telethon.client.downloads import DownloadMethods
from telethon.tl import types

from telegram_assistant.telegram_client import MediaChangedError
from telegram_assistant.telethon_client import (
    TelethonTelegramClient,
    _describe_media,
    check_media_unchanged,
    plan_image_download,
    select_photo_variant,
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
    # Animated variants and previews are no still image and never count.
    photo.video_sizes = [types.VideoSize(type="u", w=800, h=800, size=900_000)]
    photo.sizes.append(types.VideoSize(type="v", w=800, h=800, size=700_000))
    _, att = _photo(photo)
    assert att.size == 150_000
    _, preview_only = _photo(SimpleNamespace(id=1, sizes=[
        types.PhotoStrippedSize(type="i", bytes=b"1234"), types.PhotoSize(type="m", w=1, h=1, size=0),
    ]))
    assert preview_only.size is None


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
    check_media_unchanged(message, seen)
    check_media_unchanged(message, None)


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
        check_media_unchanged(now, seen)


def test_plan_applies_the_size_limit_to_the_current_file():
    assert plan_image_download(_doc_message(1, 8000), 8000) == (None, 8000)
    with pytest.raises(MediaChangedError, match="too large"):
        plan_image_download(_doc_message(1, 9000), 8000)
    with pytest.raises(MediaChangedError, match="no describable image"):
        plan_image_download(_doc_message(1, 5000, "application/pdf"), 8000)
    with pytest.raises(MediaChangedError):
        plan_image_download(SimpleNamespace(media=types.MessageMediaGeo(geo=None)), 8000)


# ---------- which photo variant is downloaded ----------

STRIPPED = types.PhotoStrippedSize(type="i", bytes=b"\x01\x02\x03\x04")
SMALL = types.PhotoSize(type="m", w=320, h=320, size=20_000)
LARGE = types.PhotoSizeProgressive(type="y", w=1280, h=1280, sizes=[9_000, 40_000, 150_000])
VIDEO = types.VideoSize(type="u", w=800, h=800, size=900_000)
NOW = datetime(2026, 1, 1, tzinfo=UTC)


def _real_photo(sizes, video_sizes=None, photo_id: int = 1) -> types.Photo:
    return types.Photo(
        id=photo_id, access_hash=11, file_reference=b"ref", date=NOW, sizes=list(sizes),
        dc_id=2, video_sizes=video_sizes,
    )


def _real_message(media) -> types.Message:
    return types.Message(id=7, peer_id=types.PeerUser(42), date=NOW, message="", media=media)


def _real_photo_message(sizes, video_sizes=None, photo_id: int = 1) -> types.Message:
    return _real_message(types.MessageMediaPhoto(photo=_real_photo(sizes, video_sizes, photo_id)))


def _real_doc_message(size: int, mime: str = "image/png") -> types.Message:
    doc = types.Document(
        id=55, access_hash=11, file_reference=b"ref", date=NOW, mime_type=mime, size=size,
        dc_id=2, attributes=[types.DocumentAttributeFilename(file_name="plan.png")],
    )
    return _real_message(types.MessageMediaDocument(document=doc))


def test_selects_largest_still_variant_of_known_size_within_limit():
    photo = _real_photo([STRIPPED, SMALL, LARGE], [VIDEO])
    assert select_photo_variant(photo, 8_000_000) == (LARGE, 150_000)
    assert select_photo_variant(photo, 150_000) == (LARGE, 150_000)
    assert select_photo_variant(photo, 149_999) == (SMALL, 20_000)
    with pytest.raises(MediaChangedError):
        select_photo_variant(photo, 19_999)


@pytest.mark.parametrize("sizes,video_sizes", [
    ([], None),
    ([STRIPPED], [VIDEO]),                                           # preview + animation only
    ([types.PhotoSize(type="x", w=1, h=1, size=0)], None),           # size not stated
    ([types.PhotoSizeProgressive(type="y", w=1, h=1, sizes=[])], None),
    ([types.PhotoSizeEmpty(type="x")], None),
    ([types.VideoSize(type="v", w=1, h=1, size=1000)], None),        # video among the sizes
    ([SMALL, types.PhotoSize(type="m", w=9, h=9, size=30_000)], None),  # letter not unique
    ([SMALL], [types.VideoSize(type="m", w=1, h=1, size=5)]),
])
def test_photo_without_addressable_still_variant_of_known_size_is_refused(sizes, video_sizes):
    with pytest.raises(MediaChangedError):
        select_photo_variant(_real_photo(sizes, video_sizes), 8_000_000)


def test_selection_matches_what_the_installed_telethon_downloads():
    """Against Telethon's own variant lookup (``DownloadMethods._get_thumb``,
    used by ``_download_photo`` on ``sizes + video_sizes``)."""
    photo = _real_photo([STRIPPED, SMALL, LARGE], [VIDEO])
    everything = photo.sizes + photo.video_sizes
    # The problem: by default Telethon takes the video variant.
    assert DownloadMethods._get_thumb(everything, None) is VIDEO
    # Naming the variant by its type letter gets exactly the selected one …
    for limit in (8_000_000, 100_000):
        variant, _ = select_photo_variant(photo, limit)
        assert DownloadMethods._get_thumb(everything, variant.type) is variant
    # … while passing a progressive size object itself would find nothing.
    assert DownloadMethods._get_thumb(everything, LARGE) is None


class _Telethon(DownloadMethods):
    """Telethon's real download_media / _download_photo / _download_document;
    only the network (get_messages, the chunked file download) is replaced."""

    def __init__(self, now, payload: bytes = b"\xff\xd8\xff-image", progress: int | None = None):
        self.now = now
        self.payload = payload
        self.progress = progress
        self.requests: list[tuple] = []     # (location, file, announced size)

    async def get_messages(self, chat_id, ids):
        return self.now

    async def _download_file(self, input_location, file=None, *, file_size=None,
                             progress_callback=None, **_kwargs):
        self.requests.append((input_location, file, file_size))
        if progress_callback is not None:
            progress_callback(self.progress or len(self.payload), file_size)
        return self.payload

    async def download_file(self, input_location, file=None, *, file_size=None,
                            progress_callback=None, **_kwargs):
        return await self._download_file(
            input_location, file, file_size=file_size, progress_callback=progress_callback,
        )


def _client(now, **kwargs) -> tuple[TelethonTelegramClient, _Telethon]:
    client = object.__new__(TelethonTelegramClient)
    client._client = _Telethon(now, **kwargs)
    return client, client._client


async def test_photo_download_requests_exactly_the_selected_variant_into_memory():
    message = _real_photo_message([STRIPPED, SMALL, LARGE], [VIDEO])
    _, seen = _describe_media(message)
    client, telethon = _client(message)
    data = await client.download_image(7, 42, expected=seen, max_bytes=8_000_000)
    assert data == b"\xff\xd8\xff-image"
    [(location, file, size)] = telethon.requests
    assert isinstance(location, types.InputPhotoFileLocation)
    assert (location.id, location.thumb_size, file, size) == (1, "y", bytes, 150_000)
    # A tighter limit moves to the next smaller still variant, never to none.
    await client.download_image(7, 42, expected=seen, max_bytes=100_000)
    assert (telethon.requests[1][0].thumb_size, telethon.requests[1][2]) == ("m", 20_000)


async def test_cached_photo_variant_is_returned_without_a_request():
    cached = types.PhotoCachedSize(type="s", w=90, h=90, bytes=b"\xff\xd8\xff-tiny")
    client, telethon = _client(_real_photo_message([STRIPPED, cached], [VIDEO]))
    assert await client.download_image(7, 42, max_bytes=8000) == b"\xff\xd8\xff-tiny"
    assert telethon.requests == []


@pytest.mark.parametrize("now", [
    _real_photo_message([STRIPPED], [VIDEO]),                          # no still variant
    _real_photo_message([types.PhotoSize(type="x", w=1, h=1, size=0)]),  # unknown size
    _real_photo_message([LARGE]),                                      # nothing within the limit
    _real_doc_message(50_000_000),
    _real_doc_message(5000, "application/pdf"),
    _real_message(None),
    None,
])
async def test_nothing_is_downloaded_without_a_file_of_known_size_within_limit(now):
    client, telethon = _client(now)
    with pytest.raises(MediaChangedError):
        await client.download_image(7, 42, max_bytes=100_000)
    assert telethon.requests == []


async def test_download_refuses_a_swapped_attachment_before_downloading():
    """History showed photo 1; by download time the message carries photo 2.
    Nothing may be downloaded, or photo 2 would be cached under photo 1's id."""
    _, seen = _describe_media(_real_photo_message([SMALL], photo_id=1))
    client, telethon = _client(_real_photo_message([SMALL], photo_id=2))
    with pytest.raises(MediaChangedError, match="replaced"):
        await client.download_image(7, 42, expected=seen, max_bytes=8000)
    assert telethon.requests == []


async def test_image_document_is_downloaded_whole_into_memory():
    message = _real_doc_message(5000)
    _, seen = _describe_media(message)
    client, telethon = _client(message, payload=b"\x89PNG\r\n\x1a\n-doc")
    assert await client.download_image(7, 42, expected=seen, max_bytes=8000) == b"\x89PNG\r\n\x1a\n-doc"
    [(location, file, size)] = telethon.requests
    assert isinstance(location, types.InputDocumentFileLocation)
    assert (location.id, location.thumb_size, file, size) == (55, "", bytes, 5000)


async def test_download_larger_than_announced_is_aborted():
    # More bytes arrive than allowed: stopped from the progress callback.
    client, _ = _client(_real_photo_message([SMALL]), progress=30_001)
    with pytest.raises(MediaChangedError, match="exceeds"):
        await client.download_image(7, 42, max_bytes=30_000)
    # Or the finished buffer is too large.
    client, _ = _client(_real_photo_message([SMALL]), payload=b"x" * 40_000, progress=1)
    with pytest.raises(MediaChangedError, match="too large"):
        await client.download_image(7, 42, max_bytes=30_000)


class _FileTelethon:
    def __init__(self, now) -> None:
        self.now = now

    async def get_messages(self, chat_id, ids):
        return self.now

    async def download_media(self, message, file):
        path = file + "photo.jpg"
        Path(path).write_bytes(b"x")
        return path


async def test_plain_download_media_is_unchanged(tmp_path):
    """media_reply style: to a file, no checks (as before this feature)."""
    client = object.__new__(TelethonTelegramClient)
    client._client = _FileTelethon(_photo_message(1, 5000))
    path = await client.download_media(7, 42, tmp_path)
    assert path.read_bytes() == b"x"
