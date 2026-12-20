"""_describe_media: which attachments are describable images, and their ids."""
from __future__ import annotations

from types import SimpleNamespace

from telethon.tl import types

from telegram_assistant.telethon_client import _describe_media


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


def test_image_document_is_describable_within_size_limit():
    name = [types.DocumentAttributeFilename(file_name="plan.png")]
    _, att = _document("image/png", 200_000, name)
    assert (att.description, att.media_id, att.image) == ("document: plan.png", "doc:55", True)
    _, big = _document("image/png", 50 * 1024 * 1024, name)
    assert big.image is False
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
