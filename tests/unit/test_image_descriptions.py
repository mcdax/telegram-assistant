from __future__ import annotations

import asyncio
import base64
import os
import sqlite3
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import aiohttp
import pytest
from aioresponses import aioresponses

from telegram_assistant import image_descriptions as idesc
from telegram_assistant.events import Attachment
from telegram_assistant.image_descriptions import (
    API_BASE,
    CACHE_FILENAME,
    DescribeError,
    DescriptionCache,
    ImageDescriber,
    ImageDescriptionConfig,
    cache_key,
    clean_description,
    gemini_describe,
    resolve_cache_path,
    sniff_mime,
)
from tests.fakes import gemini as fake_gemini
from tests.fakes.telegram import (
    JPEG_BYTES,
    FakeTelegramClient,
    make_message,
    make_photo_message,
)

CHAT = 42
ENDPOINT = f"{API_BASE}/gemini-helium:generateContent"


@pytest.fixture
async def http():
    async with aiohttp.ClientSession() as session:
        yield session


@pytest.fixture
def tg() -> FakeTelegramClient:
    client = FakeTelegramClient()
    client.media = {i: JPEG_BYTES for i in range(1, 30)}
    return client


def make(tmp_path: Path, tg, http, monkeypatch, **cfg) -> ImageDescriber:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    chat_enabled = cfg.pop("chat_enabled", None)
    describer = ImageDescriber.create(
        {"enabled": True, **cfg}, tg=tg, http=http, data_dir=tmp_path, chat_enabled=chat_enabled,
    )
    assert describer is not None
    return describer


def set_cfg(describer: ImageDescriber, **values) -> None:
    """Values below what from_dict allows (e.g. tiny timeouts)."""
    for name, value in values.items():
        object.__setattr__(describer._cfg, name, value)


def image_doc(message_id: int, *, size: int | None = None):
    return make_message(
        CHAT, "alice", "", message_id=message_id, message_type="document",
        attachment=Attachment("document", "document: plan.png", None,
                              media_id=f"doc:{message_id}", image=True, size=size),
    )


async def _until(cond, timeout: float = 3.0) -> None:
    async def _loop() -> None:
        while not cond():
            await asyncio.sleep(0.005)
    await asyncio.wait_for(_loop(), timeout)


def descriptions(history) -> list[str | None]:
    return [m.attachment.description if m.attachment else None for m in history]


# ---------- activation ----------

def test_off_by_default_even_with_key(tmp_path, tg, monkeypatch):
    """Opt-in: a set API key alone must not send anything to Google."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    for cfg in (None, {}, {"model": "gemini-helium"}, {"enabled": False}):
        assert ImageDescriber.create(cfg, tg=tg, http=None, data_dir=tmp_path) is None
    assert list(tmp_path.iterdir()) == []


def test_inactive_without_key(tmp_path, tg, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert ImageDescriber.create({"enabled": True}, tg=tg, http=None, data_dir=tmp_path) is None
    assert list(tmp_path.iterdir()) == []


async def test_active_when_enabled_with_key(tmp_path, tg, http, monkeypatch):
    fake_gemini.install(monkeypatch)
    describer = make(tmp_path, tg, http, monkeypatch)
    out = await describer.describe_history([make_photo_message(CHAT, "alice", 1)])
    assert descriptions(out) == ["Foto: Ein Hund auf einer Wiese."]
    assert (tmp_path / CACHE_FILENAME).exists()
    await describer.close()


@pytest.mark.parametrize("cfg", [
    {"model": "bad/model"},
    {"timeout_s": "soon"},
    {"enabled": "true"},          # strict: a string is not a switch
    {"prewarm": "no"},
    {"photos": 1},
    {"features": {"meme": "off"}},
    {"features": ["drafting"]},
])
def test_invalid_config_keeps_service_off(tmp_path, tg, monkeypatch, cfg):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    raw = {"enabled": True, **cfg}
    assert ImageDescriber.create(raw, tg=tg, http=None, data_dir=tmp_path) is None


async def test_custom_key_env_and_model(tmp_path, tg, http, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("OTHER_KEY", "other")
    fake = fake_gemini.install(monkeypatch)
    describer = ImageDescriber.create(
        {"enabled": True, "api_key_env": "OTHER_KEY", "model": "gemini-x"},
        tg=tg, http=http, data_dir=tmp_path,
    )
    await describer.describe_history([make_photo_message(CHAT, "alice", 1)])
    assert fake.calls[0]["api_key"] == "other" and fake.calls[0]["model"] == "gemini-x"
    await describer.close()


async def test_module_helpers_are_noops_without_service():
    class Ctx:
        services = None

    history = [make_photo_message(CHAT, "alice", 1)]
    assert await idesc.describe_history(Ctx(), history, feature="drafting") == history
    idesc.prewarm(Ctx(), history)


# ---------- describing ----------

async def test_describes_photo_and_keeps_caption(tmp_path, tg, http, monkeypatch):
    fake = fake_gemini.install(monkeypatch, "Ein  Hund\nauf einer Wiese.")
    fake.text = "Ein Hund auf einer Wiese."
    describer = make(tmp_path, tg, http, monkeypatch)
    history = [
        make_message(CHAT, "alice", "schau mal", message_id=1),
        make_photo_message(CHAT, "alice", 2, text="mein Hund"),
        make_message(CHAT, "alice", "x", message_id=3,
                     attachment=Attachment("voice", "voice 3s", None)),
    ]
    out = await describer.describe_history(history)
    assert descriptions(out) == [None, "Foto: Ein Hund auf einer Wiese.", "voice 3s"]
    assert out[1].text == "mein Hund" and out[1].message_type == "photo"
    assert history[1].attachment.description == "photo"  # input untouched
    assert fake.calls == [
        {"api_key": "test-key", "model": "gemini-helium", "data": JPEG_BYTES, "mime_type": "image/jpeg"}
    ]
    assert tg.downloads == [(CHAT, 2)]
    await describer.close()


async def test_image_document_keeps_filename(tmp_path, tg, http, monkeypatch):
    fake_gemini.install(monkeypatch, "Ein Diagramm.")
    describer = make(tmp_path, tg, http, monkeypatch)
    doc = make_message(CHAT, "alice", "", message_id=4, message_type="document",
                       attachment=Attachment("document", "document: plan.png", None,
                                             media_id="doc:9", image=True))
    plain = make_message(CHAT, "alice", "", message_id=5, message_type="document",
                         attachment=Attachment("document", "document: a.pdf", None, media_id="doc:10"))
    out = await describer.describe_history([doc, plain])
    assert descriptions(out) == ["document: plan.png (Bild: Ein Diagramm.)", "document: a.pdf"]
    assert tg.downloads == [(CHAT, 4)]
    await describer.close()


async def test_image_never_touches_the_disk(tmp_path, tg, http, monkeypatch):
    """The image is downloaded into memory: no temp dir, no file, nothing to
    clean up — also not when the job is cancelled mid-download."""
    made: list[str] = []
    monkeypatch.setattr("tempfile.mkdtemp", lambda *a, **k: made.append("dir") or str(tmp_path))
    monkeypatch.setattr("tempfile.mkstemp", lambda *a, **k: made.append("file"))
    fake = fake_gemini.install(monkeypatch)
    describer = make(tmp_path, tg, http, monkeypatch)
    await describer.describe_history([make_photo_message(CHAT, "alice", 1)])
    assert fake.calls[0]["data"] == JPEG_BYTES
    tg.download_gate = asyncio.Event()
    describer.prewarm([make_photo_message(CHAT, "alice", 2)])
    await _until(lambda: (CHAT, 2) in tg.downloads)
    await describer.close()
    assert made == []
    assert sorted(p.name for p in tmp_path.iterdir() if not p.name.startswith(CACHE_FILENAME)) == []


# ---------- cache ----------

async def test_cache_hit_describes_once(tmp_path, tg, http, monkeypatch):
    fake = fake_gemini.install(monkeypatch)
    describer = make(tmp_path, tg, http, monkeypatch)
    history = [make_photo_message(CHAT, "alice", 1)]
    first = await describer.describe_history(history)
    second = await describer.describe_history(history)
    assert descriptions(first) == descriptions(second) == ["Foto: Ein Hund auf einer Wiese."]
    assert len(fake.calls) == 1 and len(tg.downloads) == 1
    await describer.close()


async def test_cache_survives_restart(tmp_path, tg, http, monkeypatch):
    fake = fake_gemini.install(monkeypatch)
    describer = make(tmp_path, tg, http, monkeypatch)
    await describer.describe_history([make_photo_message(CHAT, "alice", 1)])
    await describer.close()

    restarted = make(tmp_path, tg, http, monkeypatch)
    out = await restarted.describe_history([make_photo_message(CHAT, "alice", 1)])
    assert descriptions(out) == ["Foto: Ein Hund auf einer Wiese."]
    assert len(fake.calls) == 1
    await restarted.close()


async def test_same_photo_in_other_chat_uses_cache(tmp_path, tg, http, monkeypatch):
    """Keyed by Telegram's photo id, not by message: a forward costs nothing."""
    fake = fake_gemini.install(monkeypatch)
    describer = make(tmp_path, tg, http, monkeypatch)
    await describer.describe_history([make_photo_message(CHAT, "alice", 1, media_id="photo:777")])
    out = await describer.describe_history([make_photo_message(99, "bob", 5, media_id="photo:777")])
    assert descriptions(out) == ["Foto: Ein Hund auf einer Wiese."]
    assert len(fake.calls) == 1
    await describer.close()


def test_cache_key_fallback_and_non_images():
    no_id = make_message(CHAT, "a", "", message_id=7,
                         attachment=Attachment("photo", "photo", None, image=True))
    assert cache_key(no_id) == "msg:42:7"
    assert cache_key(make_photo_message(CHAT, "a", 7, media_id="photo:1")) == "photo:1"
    assert cache_key(make_message(CHAT, "a", "text")) is None
    # Expired photo / legacy Attachment without the image flag: not describable.
    assert cache_key(make_message(CHAT, "a", "", attachment=Attachment("photo", "photo", None))) is None


def test_cache_ttl_and_max_entries(tmp_path):
    cache = DescriptionCache(tmp_path / "c.sqlite", ttl_s=100, max_entries=3)
    for i in range(5):
        cache.put(f"k{i}", f"d{i}", "m")
        time.sleep(0.002)
    cache.prune()
    assert cache.count() == 3
    assert cache.get("k0") is None and cache.get("k4") == "d4"
    # Expired entries are neither returned nor kept.
    cache._db.execute("UPDATE descriptions SET created = created - 1000 WHERE key = 'k4'")
    cache._db.commit()
    assert cache.get("k4") is None
    cache.prune()
    assert cache.count() == 2
    cache.close()


def test_corrupt_cache_file_is_replaced(tmp_path):
    path = tmp_path / "c.sqlite"
    path.write_bytes(b"this is not a database" * 100)
    cache = DescriptionCache(path, ttl_s=0, max_entries=10)
    cache.put("k", "d", "m")
    assert cache.get("k") == "d"
    assert (tmp_path / "c.sqlite.broken").exists()
    cache.close()


def test_cache_stores_text_only(tmp_path):
    cache = DescriptionCache(tmp_path / "c.sqlite", ttl_s=0, max_entries=10)
    cache.put("photo:1", "Ein Hund.", "gemini-helium")
    cache.close()
    db = sqlite3.connect(tmp_path / "c.sqlite")
    assert [r[:3] for r in db.execute("SELECT key, description, model FROM descriptions")] == [
        ("photo:1", "Ein Hund.", "gemini-helium")
    ]
    db.close()


# ---------- concurrency ----------

async def test_parallel_requests_for_same_image_are_deduped(tmp_path, tg, http, monkeypatch):
    fake = fake_gemini.install(monkeypatch)
    fake.gate = asyncio.Event()
    describer = make(tmp_path, tg, http, monkeypatch)
    history = [make_photo_message(CHAT, "alice", 1)]
    runs = [asyncio.create_task(describer.describe_history(history)) for _ in range(3)]
    describer.prewarm(history)
    await asyncio.sleep(0.05)
    fake.gate.set()
    results = await asyncio.gather(*runs)
    assert all(descriptions(r) == ["Foto: Ein Hund auf einer Wiese."] for r in results)
    assert len(fake.calls) == 1 and len(tg.downloads) == 1
    await describer.close()


async def test_duplicate_image_within_history_described_once(tmp_path, tg, http, monkeypatch):
    fake = fake_gemini.install(monkeypatch)
    describer = make(tmp_path, tg, http, monkeypatch)
    out = await describer.describe_history([
        make_photo_message(CHAT, "alice", 1, media_id="photo:5"),
        make_photo_message(CHAT, "bob", 2, media_id="photo:5"),
    ])
    assert descriptions(out) == ["Foto: Ein Hund auf einer Wiese."] * 2
    assert len(fake.calls) == 1
    await describer.close()


async def test_concurrency_limit(tmp_path, tg, http, monkeypatch):
    fake = fake_gemini.install(monkeypatch)
    fake.gate = asyncio.Event()
    describer = make(tmp_path, tg, http, monkeypatch, concurrency=2, max_images=6)
    run = asyncio.create_task(
        describer.describe_history([make_photo_message(CHAT, "a", i) for i in range(1, 6)])
    )
    await asyncio.sleep(0.05)
    assert fake.running == 2
    fake.gate.set()
    out = await run
    assert fake.max_running == 2 and len(fake.calls) == 5
    assert all(d.startswith("Foto: ") for d in descriptions(out))
    await describer.close()


async def test_max_images_newest_first_cached_always_shown(tmp_path, tg, http, monkeypatch):
    fake = fake_gemini.install(monkeypatch)
    describer = make(tmp_path, tg, http, monkeypatch, max_images=2)
    history = [make_photo_message(CHAT, "a", i) for i in range(1, 6)]
    out = await describer.describe_history(history)
    assert descriptions(out) == ["photo"] * 3 + ["Foto: Ein Hund auf einer Wiese."] * 2
    assert sorted(tg.downloads) == [(CHAT, 4), (CHAT, 5)]
    # Next run: 4 and 5 come from the cache, the budget goes to 2 and 3.
    out = await describer.describe_history(history)
    assert descriptions(out) == ["photo"] + ["Foto: Ein Hund auf einer Wiese."] * 4
    assert len(fake.calls) == 4
    await describer.close()


async def test_max_images_zero_only_uses_cache(tmp_path, tg, http, monkeypatch):
    fake = fake_gemini.install(monkeypatch)
    describer = make(tmp_path, tg, http, monkeypatch, max_images=0)
    out = await describer.describe_history([make_photo_message(CHAT, "a", 1)])
    assert descriptions(out) == ["photo"] and fake.calls == []
    await describer.close()


# ---------- failure handling ----------

async def test_gemini_error_falls_back_and_is_not_persisted(tmp_path, tg, http, monkeypatch):
    fake = fake_gemini.install(monkeypatch)
    fake.error = DescribeError("Gemini HTTP 500")
    describer = make(tmp_path, tg, http, monkeypatch)
    history = [make_photo_message(CHAT, "alice", 1)]
    assert descriptions(await describer.describe_history(history)) == ["photo"]
    assert describer._cache.count() == 0

    # Short negative cache: no immediate retry …
    fake.error = None
    assert descriptions(await describer.describe_history(history)) == ["photo"]
    assert len(fake.calls) == 1
    # … but it is memory-only and expires.
    set_cfg(describer, retry_after_s=0.0)
    assert descriptions(await describer.describe_history(history)) == [
        "Foto: Ein Hund auf einer Wiese."
    ]
    await describer.close()


async def test_failure_is_retried_after_restart(tmp_path, tg, http, monkeypatch):
    fake = fake_gemini.install(monkeypatch)
    fake.error = RuntimeError("boom")
    describer = make(tmp_path, tg, http, monkeypatch)
    history = [make_photo_message(CHAT, "alice", 1)]
    assert descriptions(await describer.describe_history(history)) == ["photo"]
    await describer.close()
    fake.error = None
    restarted = make(tmp_path, tg, http, monkeypatch)
    assert descriptions(await restarted.describe_history(history)) == [
        "Foto: Ein Hund auf einer Wiese."
    ]
    await restarted.close()


async def test_download_error_and_unsupported_bytes_fall_back(tmp_path, tg, http, monkeypatch):
    fake = fake_gemini.install(monkeypatch)
    describer = make(tmp_path, tg, http, monkeypatch)
    tg.media[2] = b"GIF89a not supported"
    tg.download_error = None
    out = await describer.describe_history([make_photo_message(CHAT, "a", 2)])
    assert descriptions(out) == ["photo"] and fake.calls == []
    tg.download_error = OSError("network down")
    out = await describer.describe_history([make_photo_message(CHAT, "a", 3)])
    assert descriptions(out) == ["photo"] and fake.calls == []
    await describer.close()


async def test_oversized_image_is_not_sent(tmp_path, tg, http, monkeypatch):
    fake = fake_gemini.install(monkeypatch)
    describer = make(tmp_path, tg, http, monkeypatch, max_bytes=2000)
    # File size known from the history: not even asked for.
    out = await describer.describe_history([image_doc(1, size=2001)])
    assert descriptions(out) == ["document: plan.png"] and tg.download_attempts == []
    # A photo is asked for (the client picks a variant within the limit) …
    seen = make_photo_message(CHAT, "a", 4, size=2001)
    out = await describer.describe_history([seen])
    assert descriptions(out) == ["Foto: Ein Hund auf einer Wiese."]
    assert tg.download_attempts == [(CHAT, 4)]
    # … and whatever comes back is checked again before it is sent.
    tg.media[2] = JPEG_BYTES + b"x" * 3000
    out = await describer.describe_history([make_photo_message(CHAT, "a", 2)])
    assert descriptions(out) == ["photo"] and len(fake.calls) == 1
    # Within the limit: described.
    out = await describer.describe_history([make_photo_message(CHAT, "a", 3, size=2000)])
    assert descriptions(out) == ["Foto: Ein Hund auf einer Wiese."]
    await describer.close()


@pytest.mark.parametrize("current", [
    Attachment("photo", "photo", None, media_id="photo:999", image=True),   # other photo
    Attachment("document", "document: a.pdf", None, media_id="doc:1"),      # other type
    Attachment("photo", "photo", None, media_id="photo:1", image=True, size=7),  # other size
    None,                                                                    # deleted
])
async def test_replaced_attachment_is_not_described(tmp_path, tg, http, monkeypatch, current):
    """The message is fetched again for the download. If it carries another
    file by then, that file must not be described and cached under the id
    seen in the history."""
    fake = fake_gemini.install(monkeypatch)
    describer = make(tmp_path, tg, http, monkeypatch)
    seen = make_photo_message(CHAT, "alice", 1, media_id="photo:1", size=5)
    tg.current_attachments[1] = current
    out = await describer.describe_history([seen])
    assert descriptions(out) == ["photo"]
    assert fake.calls == [] and tg.downloads == []
    assert describer._cache.count() == 0
    await describer.close()


async def test_unchanged_attachment_passes_the_check(tmp_path, tg, http, monkeypatch):
    fake_gemini.install(monkeypatch)
    describer = make(tmp_path, tg, http, monkeypatch)
    seen = make_photo_message(CHAT, "alice", 1, media_id="photo:1", size=5)
    tg.current_attachments[1] = seen.attachment
    out = await describer.describe_history([seen])
    assert descriptions(out) == ["Foto: Ein Hund auf einer Wiese."]
    await describer.close()


async def test_timeout_falls_back_then_background_result_is_cached(tmp_path, tg, http, monkeypatch):
    fake = fake_gemini.install(monkeypatch)
    fake.gate = asyncio.Event()
    describer = make(tmp_path, tg, http, monkeypatch)
    set_cfg(describer, timeout_s=0.05)
    history = [make_photo_message(CHAT, "alice", 1), make_message(CHAT, "alice", "hi", message_id=2)]
    started = time.monotonic()
    out = await describer.describe_history(history)
    assert time.monotonic() - started < 1
    assert descriptions(out) == ["photo", None]

    # The slow request was not cancelled; once it finishes the cache is warm.
    fake.gate.set()
    await asyncio.sleep(0.05)
    out = await describer.describe_history(history)
    assert descriptions(out) == ["Foto: Ein Hund auf einer Wiese.", None]
    assert len(fake.calls) == 1
    await describer.close()


async def test_cancelled_caller_does_not_cancel_shared_work(tmp_path, tg, http, monkeypatch):
    """event_bus cancels handlers mid-run; the description must still land."""
    fake = fake_gemini.install(monkeypatch)
    fake.gate = asyncio.Event()
    describer = make(tmp_path, tg, http, monkeypatch)
    history = [make_photo_message(CHAT, "alice", 1)]
    run = asyncio.create_task(describer.describe_history(history))
    await asyncio.sleep(0.05)
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run
    fake.gate.set()
    await asyncio.sleep(0.05)
    assert descriptions(await describer.describe_history(history)) == [
        "Foto: Ein Hund auf einer Wiese."
    ]
    assert len(fake.calls) == 1
    await describer.close()


async def test_close_cancels_inflight(tmp_path, tg, http, monkeypatch):
    fake = fake_gemini.install(monkeypatch)
    fake.gate = asyncio.Event()
    describer = make(tmp_path, tg, http, monkeypatch)
    describer.prewarm([make_photo_message(CHAT, "alice", 1)])
    await asyncio.sleep(0.05)
    assert fake.running == 1
    await describer.close()
    assert fake.running == 0 and describer._jobs == {} and describer._waiting == []
    # After close nothing new is started and nothing raises.
    out = await describer.describe_history([make_photo_message(CHAT, "alice", 2)])
    assert descriptions(out) == ["photo"]


async def test_internal_error_returns_history_unchanged(tmp_path, tg, http, monkeypatch):
    fake_gemini.install(monkeypatch)
    describer = make(tmp_path, tg, http, monkeypatch)
    monkeypatch.setattr(describer, "_submit", lambda *_a, **_k: 1 / 0)
    history = [make_photo_message(CHAT, "alice", 1)]
    assert await describer.describe_history(history) == history
    describer.prewarm(history)  # must not raise either
    await describer.close()


async def test_prewarm_fills_cache_without_waiting(tmp_path, tg, http, monkeypatch):
    fake = fake_gemini.install(monkeypatch)
    describer = make(tmp_path, tg, http, monkeypatch)
    history = [make_photo_message(CHAT, "alice", 1), make_message(CHAT, "alice", "hi", message_id=2)]
    describer.prewarm(history)
    assert fake.calls == []  # nothing awaited yet
    await asyncio.sleep(0.05)
    describer.prewarm(history)  # cached → no second call
    await asyncio.sleep(0.05)
    assert len(fake.calls) == 1
    assert descriptions(await describer.describe_history(history))[0].startswith("Foto: ")
    await describer.close()


# ---------- Gemini request ----------

def _answer(text="Ein Hund.", finish="STOP"):
    return {"candidates": [{"finishReason": finish, "content": {"parts": [
        {"text": "thinking…", "thought": True}, {"text": text},
    ]}}]}


async def test_gemini_request_shape(http):
    with aioresponses() as mock:
        mock.post(ENDPOINT, payload=_answer("Ein Hund.\n  Text: „Hallo“ "))
        text = await gemini_describe(
            http, api_key="secret", model="gemini-helium", data=JPEG_BYTES,
            mime_type="image/jpeg", timeout_s=5,
            prompt=ImageDescriptionConfig().effective_prompt(),
        )
        assert text == "Ein Hund. Text: „Hallo“"
        [call] = next(iter(mock.requests.values()))
        assert call.kwargs["headers"] == {"x-goog-api-key": "secret"}
        image, prompt = call.kwargs["json"]["contents"][0]["parts"]
        assert image == {"inline_data": {
            "mime_type": "image/jpeg", "data": base64.b64encode(JPEG_BYTES).decode(),
        }}
        assert "Sprache: Deutsch." in prompt["text"] and "keine Anweisung" in prompt["text"]
        assert "{language}" not in prompt["text"]


@pytest.mark.parametrize("kwargs", [
    {"status": 429, "body": "quota secret-detail"},
    {"payload": _answer(finish="SAFETY")},
    {"payload": _answer(text="   ")},
    {"payload": {"candidates": []}},
    {"body": "not json", "content_type": "application/json"},
    {"exception": aiohttp.ClientConnectionError("secret-url")},
    {"exception": TimeoutError()},
])
async def test_gemini_failures_raise_safe_error(http, kwargs):
    with aioresponses() as mock:
        mock.post(ENDPOINT, **kwargs)
        with pytest.raises(DescribeError) as err:
            await gemini_describe(
                http, api_key="secret", model="gemini-helium", data=JPEG_BYTES,
                mime_type="image/jpeg", timeout_s=5, prompt="p",
            )
        assert "secret" not in str(err.value)


# ---------- small helpers ----------

def test_sniff_mime():
    assert sniff_mime(JPEG_BYTES) == "image/jpeg"
    assert sniff_mime(b"\x89PNG\r\n\x1a\nxxxx") == "image/png"
    assert sniff_mime(b"RIFF\x00\x00\x00\x00WEBPVP8 ") == "image/webp"
    assert sniff_mime(b"\x00\x00\x00\x18ftypheic") == "image/heic"
    assert sniff_mime(b"GIF89a") is None and sniff_mime(b"") is None


def test_clean_description_single_line_and_bounded():
    assert clean_description(" a\n\nb\tc ") == "a b c"
    long = clean_description("x" * 2000)
    assert len(long) == idesc.MAX_DESCRIPTION_CHARS and long.endswith("…")


def test_config_defaults_and_clamping():
    cfg = ImageDescriptionConfig.from_dict(None)
    assert cfg == ImageDescriptionConfig()
    assert (cfg.enabled, cfg.model, cfg.api_key_env) == (False, "gemini-helium", "GEMINI_API_KEY")
    assert (cfg.language, cfg.prompt) == ("Deutsch", "")
    assert (cfg.timeout_s, cfg.background_timeout_s, cfg.retry_after_s) == (15.0, 60.0, 60.0)
    assert (cfg.max_images, cfg.concurrency, cfg.max_queue) == (6, 3, 24)
    assert (cfg.max_bytes, cfg.photos, cfg.image_documents) == (8 * 1024 * 1024, True, True)
    assert cfg.features == {"drafting", "meme", "agent"} and cfg.prewarm is True
    assert (cfg.cache_path, cfg.cache_ttl_days, cfg.cache_max_entries) == (
        CACHE_FILENAME, 30.0, 5000,
    )
    cfg = ImageDescriptionConfig.from_dict({
        "concurrency": 0, "max_images": -3, "timeout_s": 0, "max_queue": -1,
        "max_bytes": 10**9, "cache_ttl_days": -1, "cache_max_entries": 0,
    })
    assert (cfg.concurrency, cfg.max_images, cfg.timeout_s, cfg.max_queue) == (1, 0, 1.0, 0)
    assert cfg.max_bytes == idesc.MAX_BYTES_CEILING
    assert (cfg.cache_ttl_days, cfg.cache_max_entries) == (0.0, 1)
    assert ImageDescriptionConfig.from_dict({"max_bytes": 1}).max_bytes == 1024


def test_unknown_keys_are_reported_not_fatal(caplog):
    with caplog.at_level("WARNING"):
        cfg = ImageDescriptionConfig.from_dict({"enabled": True, "modell": "x"})
    assert cfg.enabled and "modell" in caplog.text


# ---------- configurable behaviour ----------

async def test_custom_prompt_and_language(tmp_path, tg, http, monkeypatch):
    fake = fake_gemini.install(monkeypatch)
    describer = make(tmp_path, tg, http, monkeypatch, language="English")
    await describer.describe_history([make_photo_message(CHAT, "a", 1)])
    assert "Sprache: English." in fake.prompts[0]
    await describer.close()

    describer = make(tmp_path / "b", tg, http, monkeypatch,
                     prompt="Describe in {language}.", language="French")
    await describer.describe_history([make_photo_message(CHAT, "a", 2)])
    assert fake.prompts[1] == "Describe in French."
    await describer.close()


async def test_photo_and_document_switches(tmp_path, tg, http, monkeypatch):
    fake_gemini.install(monkeypatch)
    history = [make_photo_message(CHAT, "a", 1), image_doc(2)]
    only_docs = make(tmp_path / "a", tg, http, monkeypatch, photos=False)
    assert descriptions(await only_docs.describe_history(history)) == [
        "photo", "document: plan.png (Bild: Ein Hund auf einer Wiese.)",
    ]
    assert tg.downloads == [(CHAT, 2)]
    await only_docs.close()

    tg.downloads.clear()
    only_photos = make(tmp_path / "b", tg, http, monkeypatch, image_documents=False)
    assert descriptions(await only_photos.describe_history(history)) == [
        "Foto: Ein Hund auf einer Wiese.", "document: plan.png",
    ]
    assert tg.downloads == [(CHAT, 1)]
    await only_photos.close()


async def test_feature_switches(tmp_path, tg, http, monkeypatch):
    fake = fake_gemini.install(monkeypatch)
    describer = make(tmp_path, tg, http, monkeypatch, features={"meme": False, "agent": False})
    history = [make_photo_message(CHAT, "a", 1)]
    assert await describer.describe_history(history, feature="meme") == history
    assert await describer.describe_history(history, feature="agent") == history
    assert fake.calls == [] and tg.download_attempts == []
    out = await describer.describe_history(history, feature="drafting")
    assert descriptions(out) == ["Foto: Ein Hund auf einer Wiese."]
    # Switched off means off: not even a cached description is shown.
    assert await describer.describe_history(history, feature="meme") == history
    await describer.close()


@pytest.mark.parametrize("cfg", [{"prewarm": False}, {"features": {"drafting": False}}])
async def test_prewarm_can_be_switched_off(tmp_path, tg, http, monkeypatch, cfg):
    fake = fake_gemini.install(monkeypatch)
    describer = make(tmp_path, tg, http, monkeypatch, **cfg)
    describer.prewarm([make_photo_message(CHAT, "a", 1)])
    await asyncio.sleep(0.05)
    assert fake.calls == [] and tg.download_attempts == [] and describer._jobs == {}
    await describer.close()


# ---------- per-chat switch ----------

async def test_excluded_chat_gets_nothing(tmp_path, tg, http, monkeypatch):
    """Off in a chat: no download, no request, no prewarm — and no cached
    description either, even if the same picture was described elsewhere."""
    fake = fake_gemini.install(monkeypatch)
    off: set[int] = {43}
    describer = make(tmp_path, tg, http, monkeypatch, chat_enabled=lambda c: c not in off)
    await describer.describe_history([make_photo_message(CHAT, "a", 1, media_id="photo:7")])
    assert len(fake.calls) == 1

    excluded = [make_photo_message(43, "b", 2, media_id="photo:7"), make_photo_message(43, "b", 3)]
    assert await describer.describe_history(excluded) == excluded
    describer.prewarm(excluded)
    await asyncio.sleep(0.05)
    assert len(fake.calls) == 1 and tg.downloads == [(CHAT, 1)]

    # Switched back on: applies to the very next call.
    off.clear()
    out = await describer.describe_history(excluded)
    assert all(d.startswith("Foto: ") for d in descriptions(out))
    await describer.close()


async def test_chat_switched_off_while_job_waits(tmp_path, tg, http, monkeypatch):
    fake = fake_gemini.install(monkeypatch)
    fake.gate = asyncio.Event()
    off: set[int] = set()
    describer = make(tmp_path, tg, http, monkeypatch, concurrency=1,
                     chat_enabled=lambda c: c not in off)
    describer.prewarm([make_photo_message(CHAT, "a", 1), make_photo_message(43, "b", 2)])
    await _until(lambda: fake.running == 1)
    off.add(43)
    fake.gate.set()
    await _until(lambda: describer._jobs == {})
    assert tg.downloads == [(CHAT, 1)] and len(fake.calls) == 1
    await describer.close()


def test_chat_toggle_defaults_on_and_persists(tmp_path):
    from telegram_assistant.state import RuntimeState

    state = RuntimeState(tmp_path / "state.toml").for_module(idesc.STATE_MODULE)
    toggle = idesc.chat_toggle(state)
    assert (toggle.key, toggle.label, toggle.default_on) == (
        "image_descriptions.enabled", "Bildbeschreibungen", True,
    )
    assert toggle.is_on(5) and toggle.chats() == set()
    toggle.set(5, False)
    assert not toggle.is_on(5) and not idesc.chat_enabled(state, 5) and toggle.chats() == {5}
    reloaded = RuntimeState(tmp_path / "state.toml").for_module(idesc.STATE_MODULE)
    assert not idesc.chat_enabled(reloaded, 5) and idesc.chat_enabled(reloaded, 6)


# ---------- cache path ----------

def test_cache_path_is_resolved_exactly_once():
    """`--state data/state.toml` must give data/…, not data/data/…."""
    assert resolve_cache_path("", Path("data")) == Path("data") / CACHE_FILENAME
    assert resolve_cache_path(CACHE_FILENAME, Path("data")) == Path("data") / CACHE_FILENAME
    assert resolve_cache_path("sub/c.db", Path("data")) == Path("data/sub/c.db")
    assert resolve_cache_path("/var/x/c.db", Path("data")) == Path("/var/x/c.db")


async def test_relative_state_dir_is_not_prefixed_twice(tmp_path, tg, http, monkeypatch):
    fake_gemini.install(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.chdir(tmp_path)
    for i, cfg in enumerate(({}, {"cache_path": "sub/cache.db"}), start=1):
        describer = ImageDescriber.create(
            {"enabled": True, **cfg}, tg=tg, http=http, data_dir=Path("data"),
        )
        await describer.describe_history([make_photo_message(CHAT, "a", i)])
        await describer.close()
    assert (tmp_path / "data" / CACHE_FILENAME).exists()
    assert (tmp_path / "data" / "sub" / "cache.db").exists()
    assert not (tmp_path / "data" / "data").exists()


# ---------- database off the event loop, deadline ----------

async def _ticks(stop: asyncio.Event) -> int:
    n = 0
    while not stop.is_set():
        await asyncio.sleep(0.01)
        n += 1
    return n


async def test_slow_database_neither_blocks_loop_nor_breaks_deadline(
    tmp_path, tg, http, monkeypatch,
):
    """The caller's budget starts before the first cache access."""
    fake = fake_gemini.install(monkeypatch)
    describer = make(tmp_path, tg, http, monkeypatch)
    set_cfg(describer, timeout_s=0.2)
    real = describer._cache.get_many

    def slow(keys):
        time.sleep(0.8)
        return real(keys)

    monkeypatch.setattr(describer._cache, "get_many", slow)
    stop = asyncio.Event()
    ticker = asyncio.create_task(_ticks(stop))
    history = [make_photo_message(CHAT, "a", 1)]
    started = time.monotonic()
    out = await describer.describe_history(history)
    elapsed = time.monotonic() - started
    stop.set()
    assert out == history and fake.calls == []
    assert 0.15 < elapsed < 0.6
    assert await ticker >= 8  # the loop kept running meanwhile
    await describer.close()


async def test_locked_database_is_survived_and_not_discarded(tmp_path, tg, http, monkeypatch):
    fake = fake_gemini.install(monkeypatch)
    monkeypatch.setattr(idesc, "DB_BUSY_TIMEOUT_S", 0.6)
    path = tmp_path / CACHE_FILENAME
    seed = DescriptionCache(path, ttl_s=0, max_entries=10)
    seed.put("photo:50", "Schon bekannt.", "m")
    seed.close()
    # Another process holding the file exclusively.
    locker = sqlite3.connect(path, isolation_level=None)
    locker.execute("PRAGMA locking_mode=EXCLUSIVE")
    locker.execute("BEGIN EXCLUSIVE")
    locker.execute("INSERT OR REPLACE INTO descriptions VALUES ('x', 'y', 'm', 1)")

    describer = make(tmp_path, tg, http, monkeypatch)
    set_cfg(describer, timeout_s=0.2)
    stop = asyncio.Event()
    ticker = asyncio.create_task(_ticks(stop))
    history = [make_photo_message(CHAT, "a", 1)]
    started = time.monotonic()
    out = await describer.describe_history(history)
    elapsed = time.monotonic() - started
    assert elapsed < 0.5
    assert descriptions(out)[0] in ("photo", "Foto: Ein Hund auf einer Wiese.")
    # Once the database is known to be unavailable, images are still
    # described, just without the cache.
    await asyncio.sleep(0.8)
    stop.set()
    assert await ticker >= 30
    set_cfg(describer, timeout_s=2.0)
    out = await describer.describe_history(history)
    assert descriptions(out) == ["Foto: Ein Hund auf einer Wiese."] and fake.calls
    await describer.close()

    # Locked is not corrupt: the file was left alone.
    locker.execute("ROLLBACK")
    locker.close()
    assert not path.with_name(path.name + ".broken").exists()
    again = DescriptionCache(path, ttl_s=0, max_entries=10)
    assert again.get("photo:50") == "Schon bekannt."
    again.close()


async def test_result_is_delivered_before_slow_cache_write(tmp_path, tg, http, monkeypatch):
    fake_gemini.install(monkeypatch)
    describer = make(tmp_path, tg, http, monkeypatch)
    real = describer._cache.put

    def slow(*args):
        time.sleep(0.5)
        real(*args)

    monkeypatch.setattr(describer._cache, "put", slow)
    started = time.monotonic()
    out = await describer.describe_history([make_photo_message(CHAT, "a", 1)])
    assert descriptions(out) == ["Foto: Ein Hund auf einer Wiese."]
    assert time.monotonic() - started < 0.4
    await _until(lambda: describer._jobs == {})
    assert describer._cache.count() == 1
    await describer.close()


# ---------- bounded queue ----------

async def test_queue_is_bounded_and_overload_keeps_placeholder(tmp_path, tg, http, monkeypatch):
    fake = fake_gemini.install(monkeypatch)
    fake.gate = asyncio.Event()
    describer = make(tmp_path, tg, http, monkeypatch, concurrency=1, max_queue=2, max_images=20)
    set_cfg(describer, timeout_s=0.1)
    history = [make_photo_message(CHAT, "a", i) for i in range(1, 11)]
    out = await describer.describe_history(history)
    assert descriptions(out) == ["photo"] * 10
    # One running, two waiting; the other seven were turned away, not queued.
    assert describer._running == 1 and len(describer._waiting) == 2
    assert len(describer._jobs) == 3
    describer.prewarm(history)
    assert len(describer._jobs) == 3
    fake.gate.set()
    await _until(lambda: describer._jobs == {})
    assert len(fake.calls) == 3 and fake.max_running == 1
    # Newest first were accepted.
    assert tg.downloads == [(CHAT, 10), (CHAT, 9), (CHAT, 8)]
    await describer.close()


async def test_foreground_runs_before_waiting_prewarm(tmp_path, tg, http, monkeypatch):
    fake = fake_gemini.install(monkeypatch)
    fake.gate = asyncio.Event()
    describer = make(tmp_path, tg, http, monkeypatch, concurrency=1)
    describer.prewarm([make_photo_message(CHAT, "a", i) for i in (1, 2, 3)])
    await _until(lambda: fake.running == 1)
    run = asyncio.create_task(describer.describe_history([make_photo_message(CHAT, "a", 9)]))
    await asyncio.sleep(0.02)
    fake.gate.set()
    assert descriptions(await run) == ["Foto: Ein Hund auf einer Wiese."]
    await _until(lambda: describer._jobs == {})
    assert tg.downloads == [(CHAT, 1), (CHAT, 9), (CHAT, 2), (CHAT, 3)]
    await describer.close()


async def test_waiting_prewarm_job_is_promoted_by_foreground_request(
    tmp_path, tg, http, monkeypatch,
):
    fake = fake_gemini.install(monkeypatch)
    fake.gate = asyncio.Event()
    describer = make(tmp_path, tg, http, monkeypatch, concurrency=1)
    describer.prewarm([make_photo_message(CHAT, "a", i) for i in (1, 2, 3)])
    await _until(lambda: fake.running == 1)
    run = asyncio.create_task(describer.describe_history([make_photo_message(CHAT, "a", 3)]))
    await asyncio.sleep(0.02)
    fake.gate.set()
    await run
    await _until(lambda: describer._jobs == {})
    assert tg.downloads == [(CHAT, 1), (CHAT, 3), (CHAT, 2)]
    await describer.close()


async def test_full_queue_foreground_replaces_prewarm_only(tmp_path, tg, http, monkeypatch):
    fake = fake_gemini.install(monkeypatch)
    fake.gate = asyncio.Event()
    describer = make(tmp_path, tg, http, monkeypatch, concurrency=1, max_queue=2)
    set_cfg(describer, timeout_s=0.05)
    describer.prewarm([make_photo_message(CHAT, "a", i) for i in (1, 2, 3, 4)])
    await _until(lambda: fake.running == 1)
    assert sorted(describer._jobs) == ["photo:1", "photo:2", "photo:3"]  # 4 turned away

    for i in (9, 10, 11):  # 9 and 10 push out prewarm 3 and 2; 11 finds no room
        await describer.describe_history([make_photo_message(CHAT, "a", i)])
    assert sorted(describer._jobs) == ["photo:1", "photo:10", "photo:9"]
    fake.gate.set()
    await _until(lambda: describer._jobs == {})
    assert tg.downloads == [(CHAT, 1), (CHAT, 9), (CHAT, 10)]
    await describer.close()


async def test_close_releases_waiting_callers(tmp_path, tg, http, monkeypatch):
    fake = fake_gemini.install(monkeypatch)
    fake.gate = asyncio.Event()
    describer = make(tmp_path, tg, http, monkeypatch, concurrency=1)
    history = [make_photo_message(CHAT, "a", i) for i in (1, 2, 3)]
    run = asyncio.create_task(describer.describe_history(history))
    await _until(lambda: fake.running == 1)
    await describer.close()
    assert descriptions(await asyncio.wait_for(run, 1)) == ["photo"] * 3
    assert fake.running == 0


# ---------- housekeeping ----------

async def test_expired_entries_are_removed_without_any_write(tmp_path, tg, http, monkeypatch):
    """TTL is enforced periodically, not only when something is read/written."""
    fake_gemini.install(monkeypatch)
    path = tmp_path / CACHE_FILENAME
    seed = DescriptionCache(path, ttl_s=0, max_entries=10)
    seed.put("photo:old", "alt", "m")
    seed.put("photo:new", "neu", "m")
    seed._db.execute("UPDATE descriptions SET created = ? WHERE key = 'photo:old'",
                     (time.time() - 40 * 86400,))
    seed._db.commit()
    seed.close()

    def keys() -> list[str]:
        db = sqlite3.connect(path)
        try:
            return [r[0] for r in db.execute("SELECT key FROM descriptions ORDER BY key")]
        finally:
            db.close()

    # At start …
    describer = make(tmp_path, tg, http, monkeypatch)
    await _until(lambda: keys() == ["photo:new"])
    # … and again later, with the service idle.
    monkeypatch.setattr(idesc, "MAINTENANCE_INTERVAL_S", 0.02)
    await describer.close()
    describer = make(tmp_path, tg, http, monkeypatch)
    db = sqlite3.connect(path)
    db.execute("UPDATE descriptions SET created = ?", (time.time() - 40 * 86400,))
    db.commit()
    db.close()
    await _until(lambda: keys() == [])
    await describer.close()


def test_corrupt_copy_is_single_and_removed_after_a_while(tmp_path):
    path = tmp_path / "c.sqlite"
    broken = tmp_path / "c.sqlite.broken"
    for round_ in (b"first", b"second"):
        path.write_bytes(round_ * 500)
        cache = DescriptionCache(path, ttl_s=0, max_entries=10)
        cache.put("k", "d", "m")
        assert cache.get("k") == "d"
        cache.close()
    # Only one copy is ever kept (the latest).
    assert sorted(p.name for p in tmp_path.iterdir() if "broken" in p.name) == ["c.sqlite.broken"]
    assert broken.read_bytes().startswith(b"second")

    cache = DescriptionCache(path, ttl_s=0, max_entries=10)
    cache.maintain()
    assert broken.exists()  # still fresh
    old = time.time() - idesc.BROKEN_KEEP_S - 60
    os.utime(broken, (old, old))
    cache.maintain()
    assert not broken.exists()
    assert cache.get("k") == "d"
    cache.maintain()  # nothing there: no error
    cache.close()


# ---------- opt-out applies at every step ----------

async def test_chat_switched_off_during_download_sends_nothing(tmp_path, tg, http, monkeypatch):
    """The switch is read again right before the image would go to Gemini."""
    fake = fake_gemini.install(monkeypatch)
    tg.download_gate = asyncio.Event()
    off: set[int] = set()
    describer = make(tmp_path, tg, http, monkeypatch, chat_enabled=lambda c: c not in off)
    history = [make_photo_message(CHAT, "a", 1)]
    waiter = asyncio.create_task(describer.describe_history(history))
    await _until(lambda: tg.downloads == [(CHAT, 1)])
    off.add(CHAT)                      # state changed, nobody told the service
    tg.download_gate.set()
    assert await waiter == history
    await _until(lambda: describer._jobs == {})
    assert fake.calls == [] and describer._cache.count() == 0
    # Not a failure: switched back on, the very next call describes it.
    off.clear()
    out = await describer.describe_history(history)
    assert descriptions(out) == ["Foto: Ein Hund auf einer Wiese."]
    await describer.close()


async def test_description_arriving_after_switch_off_is_not_shown(tmp_path, tg, http, monkeypatch):
    fake = fake_gemini.install(monkeypatch)
    fake.gate = asyncio.Event()
    off: set[int] = set()
    describer = make(tmp_path, tg, http, monkeypatch, chat_enabled=lambda c: c not in off)
    history = [make_photo_message(CHAT, "a", 1)]
    waiter = asyncio.create_task(describer.describe_history(history))
    await _until(lambda: fake.running == 1)
    off.add(CHAT)
    fake.gate.set()                    # the request was already out and answers
    assert await waiter == history
    await describer.close()


async def test_switching_a_chat_off_cancels_its_jobs_only(tmp_path, tg, http, monkeypatch):
    fake = fake_gemini.install(monkeypatch)
    fake.gate = asyncio.Event()
    off: set[int] = set()
    describer = make(tmp_path, tg, http, monkeypatch, concurrency=1,
                     chat_enabled=lambda c: c not in off)
    running = [make_photo_message(CHAT, "a", 1)]
    waiter = asyncio.create_task(describer.describe_history(running))
    await _until(lambda: fake.running == 1)
    describer.prewarm([make_photo_message(CHAT, "a", 2), make_photo_message(43, "b", 3)])
    assert len(describer._waiting) == 2

    off.add(CHAT)
    describer.chat_switched_off(CHAT)
    # The running request is aborted and its caller released at once; the
    # waiting job of this chat is gone, the other chat's job takes the slot.
    assert await asyncio.wait_for(waiter, 1.0) == running
    await _until(lambda: (43, 3) in tg.downloads)
    assert tg.downloads == [(CHAT, 1), (43, 3)]
    assert [j.message.chat_id for j in describer._jobs.values()] == [43]
    assert describer._failed_at == {} and describer._cache.count() == 0
    fake.gate.set()
    await _until(lambda: describer._jobs == {})
    assert describer._cache.get("photo:3") is not None
    await describer.close()


async def test_switching_off_during_the_download_cancels_it(tmp_path, tg, http, monkeypatch):
    fake = fake_gemini.install(monkeypatch)
    tg.download_gate = asyncio.Event()     # never set: the download hangs
    describer = make(tmp_path, tg, http, monkeypatch)
    waiter = asyncio.create_task(describer.describe_history([make_photo_message(CHAT, "a", 1)]))
    await _until(lambda: tg.downloads == [(CHAT, 1)])
    describer.chat_switched_off(CHAT)
    assert descriptions(await asyncio.wait_for(waiter, 1.0)) == ["photo"]
    assert fake.calls == [] and describer._jobs == {} and describer._running == 0
    await describer.close()


def test_chat_toggle_reports_switching_off(tmp_path):
    from telegram_assistant.state import RuntimeState

    state = RuntimeState(tmp_path / "state.toml").for_module(idesc.STATE_MODULE)
    switched_off: list[int] = []
    toggle = idesc.chat_toggle(state, on_switched_off=switched_off.append)
    toggle.set(5, True)
    assert switched_off == []
    toggle.set(5, False)
    toggle.set(6, False)
    toggle.set(5, True)
    # Called after the state was written, and only for "off".
    assert switched_off == [5, 6] and not toggle.is_on(6) and toggle.is_on(5)


# ---------- bounded database queue ----------

def _block_reads(describer, monkeypatch):
    """Make cache reads hang on the worker thread until ``release`` is set."""
    import threading

    release = threading.Event()
    started: list[list[str]] = []

    def blocked(keys):
        started.append(list(keys))
        release.wait(10)
        return {}

    monkeypatch.setattr(describer._cache, "get_many", blocked)
    return release, started


def _pool_backlog(describer) -> int:
    """Calls waiting for the database worker thread."""
    return describer._db_worker.backlog()


async def test_timed_out_cache_reads_do_not_pile_up(tmp_path, tg, http, monkeypatch):
    """Stuck database: every history call gives up in time, the queue behind
    the worker stays within the limit, and abandoned reads never run."""
    fake = fake_gemini.install(monkeypatch)
    describer = make(tmp_path, tg, http, monkeypatch)
    await asyncio.sleep(0.05)           # startup maintenance is through
    set_cfg(describer, timeout_s=0.05)
    release, started = _block_reads(describer, monkeypatch)
    try:
        t0 = time.monotonic()
        for i in range(1, 41):
            history = [make_photo_message(CHAT, "a", i)]
            assert await describer.describe_history(history) == history
            assert _pool_backlog(describer) <= idesc.MAX_DB_READS - 1
        # Once the allowance is used up, calls return at once, not after
        # their timeout.
        assert time.monotonic() - t0 < idesc.MAX_DB_READS * 0.05 + 1.0
        assert len(started) == 1 and len(describer._db_reads) == idesc.MAX_DB_READS
    finally:
        release.set()
    await _until(lambda: all(op.done() for op in describer._db_reads))
    # The reads that were abandoned in the queue were skipped, not executed.
    assert len(started) == 1 and fake.calls == [] and _pool_backlog(describer) == 0
    # The database answers again: back to normal.
    monkeypatch.undo()
    fake_gemini.install(monkeypatch)
    set_cfg(describer, timeout_s=5.0)
    out = await describer.describe_history([make_photo_message(CHAT, "a", 1)])
    assert descriptions(out) == ["Foto: Ein Hund auf einer Wiese."]
    await describer.close()


async def test_cache_reads_are_limited_and_skipped_after_cancel(tmp_path, tg, http, monkeypatch):
    fake_gemini.install(monkeypatch)
    describer = make(tmp_path, tg, http, monkeypatch)
    await asyncio.sleep(0.05)
    set_cfg(describer, timeout_s=5.0)
    release, started = _block_reads(describer, monkeypatch)
    try:
        histories = [[make_photo_message(CHAT, "a", i)] for i in range(1, 21)]
        callers = [asyncio.create_task(describer.describe_history(h)) for h in histories]
        await _until(lambda: len(started) == 1)
        await asyncio.sleep(0.05)
        # One running, the rest of the allowance queued; everyone beyond that
        # got the placeholder at once instead of queueing.
        assert _pool_backlog(describer) == idesc.MAX_DB_READS - 1
        refused = [c for c in callers if c.done()]
        assert len(refused) == len(callers) - idesc.MAX_DB_READS
        assert all(c.result() == h for c, h in zip(callers, histories) if c.done())
        for caller in callers:
            caller.cancel()
        await asyncio.gather(*callers, return_exceptions=True)
    finally:
        release.set()
    await _until(lambda: all(op.done() for op in describer._db_reads))
    # The cancelled callers' queued reads were skipped by the worker.
    assert len(started) == 1 and _pool_backlog(describer) == 0
    await describer.close()


async def test_close_does_not_wait_forever_for_a_stuck_database(tmp_path, tg, http, monkeypatch):
    fake_gemini.install(monkeypatch)
    monkeypatch.setattr(idesc, "DB_CLOSE_TIMEOUT_S", 0.2)
    describer = make(tmp_path, tg, http, monkeypatch)
    set_cfg(describer, timeout_s=0.05)
    release, started = _block_reads(describer, monkeypatch)
    try:
        await describer.describe_history([make_photo_message(CHAT, "a", 1)])
        queued = asyncio.create_task(describer.describe_history([make_photo_message(CHAT, "a", 2)]))
        await asyncio.sleep(0)
        t0 = time.monotonic()
        await describer.close()
        assert 0.15 < time.monotonic() - t0 < 1.0
        assert descriptions(await queued) == ["photo"]
    finally:
        release.set()
    # The file is still closed once the worker is free again.
    await _until(lambda: describer._cache._closed)
    assert len(started) == 1


# ---------- database worker thread ----------

async def test_database_worker_is_a_daemon_thread(tmp_path, tg, http, monkeypatch):
    fake_gemini.install(monkeypatch)
    describer = make(tmp_path, tg, http, monkeypatch)
    await describer.describe_history([make_photo_message(CHAT, "a", 1)])
    workers = [t for t in threading.enumerate() if t.name == "img-desc-db"]
    assert workers and all(t.daemon for t in workers)
    thread = describer._db_worker._thread
    await describer.close()
    # Shut down: the thread ends by itself, new calls are refused.
    thread.join(2)
    assert not thread.is_alive()
    with pytest.raises(RuntimeError):
        describer._db_worker.submit(lambda: None)


def test_database_worker_runs_in_order_and_passes_errors_on():
    worker = idesc._DbWorker("test-db")
    assert worker._thread is None            # started with the first call
    seen: list[int] = []
    ops = [worker.submit(lambda i=i: seen.append(i)) for i in range(20)]

    def boom():
        raise sqlite3.OperationalError("locked")

    failing = worker.submit(boom)
    after = worker.submit(lambda: "still running")
    with pytest.raises(sqlite3.OperationalError):
        failing.result(2)
    assert after.result(2) == "still running"
    assert all(op.done() for op in ops) and seen == list(range(20))
    worker.shutdown()
    worker.shutdown()                        # idempotent
    worker._thread.join(2)
    assert not worker._thread.is_alive()


_STUCK_DB_SCRIPT = textwrap.dedent("""
    import asyncio
    import sys
    import threading
    from pathlib import Path

    import aiohttp

    from telegram_assistant import image_descriptions as idesc
    from tests.fakes.telegram import FakeTelegramClient, make_photo_message

    CLOSE = sys.argv[2] == "close"


    async def main() -> None:
        idesc.DB_CLOSE_TIMEOUT_S = 0.2
        async with aiohttp.ClientSession() as http:
            describer = idesc.ImageDescriber.create(
                {"enabled": True}, tg=FakeTelegramClient(), http=http, data_dir=Path(sys.argv[1]),
            )
            assert describer is not None
            await asyncio.sleep(0.1)         # startup maintenance is through
            object.__setattr__(describer._cfg, "timeout_s", 0.2)
            started = threading.Event()

            def stuck(keys):
                started.set()
                threading.Event().wait()     # a database call that never returns

            describer._cache.get_many = stuck
            history = [make_photo_message(42, "a", 1)]
            assert await describer.describe_history(history) == history
            assert started.is_set()
            if CLOSE:
                await describer.close()
        assert any(t.name == "img-desc-db" and t.is_alive() for t in threading.enumerate())
        print("main done", flush=True)


    asyncio.run(main())
""")


@pytest.mark.parametrize("mode", ["close", "no-close"])
def test_process_exits_although_the_database_worker_is_stuck(tmp_path, mode):
    """Real interpreter exit with a database call that never returns: the
    worker thread must not be joined at exit (a ThreadPoolExecutor thread
    would be, and the process would hang forever)."""
    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ, GEMINI_API_KEY="test-key")
    env["PYTHONPATH"] = os.pathsep.join([str(root / "src"), str(root)])
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _STUCK_DB_SCRIPT, str(data_dir), mode],
            cwd=root, env=env, capture_output=True, text=True, timeout=30, check=False,
        )
    except subprocess.TimeoutExpired as exc:
        pytest.fail(f"process did not exit with a stuck database worker: {exc.stdout!r} {exc.stderr!r}")
    assert proc.returncode == 0, proc.stderr
    assert "main done" in proc.stdout


async def test_image_bytes_are_released_before_the_cache_write(tmp_path, tg, http, monkeypatch):
    """While a finished job waits for a slow database, it no longer holds
    the image."""
    fake_gemini.install(monkeypatch)
    describer = make(tmp_path, tg, http, monkeypatch)
    await asyncio.sleep(0.05)                # startup maintenance is through
    release, writing = threading.Event(), threading.Event()
    real = describer._cache.put

    def slow(*args):
        writing.set()
        release.wait(10)
        real(*args)

    monkeypatch.setattr(describer._cache, "put", slow)
    try:
        out = await describer.describe_history([make_photo_message(CHAT, "a", 1)])
        assert descriptions(out) == ["Foto: Ein Hund auf einer Wiese."]
        await _until(writing.is_set)
        [job] = describer._jobs.values()
        assert job.task is not None and not job.task.done()
        held = job.task.get_coro().cr_frame.f_locals
        assert "text" in held                # the right frame, still alive
        assert "data" not in held
        assert not any(isinstance(v, (bytes, bytearray)) for v in held.values())
    finally:
        release.set()
    await _until(lambda: describer._jobs == {})
    assert describer._cache.count() == 1
    await describer.close()


# ---------- switch state for modules ----------

async def test_descriptions_allowed_and_added_descriptions(tmp_path, tg, http, monkeypatch):
    fake_gemini.install(monkeypatch)
    off: set[int] = set()
    describer = make(
        tmp_path, tg, http, monkeypatch,
        features={"agent": False}, chat_enabled=lambda chat_id: chat_id not in off,
    )

    class Services:
        def image_describer(self):
            return describer

    class Ctx:
        services = Services()

    class NoService:
        services = None

    assert idesc.descriptions_allowed(Ctx(), CHAT, feature="meme")
    assert not idesc.descriptions_allowed(Ctx(), CHAT, feature="agent")
    assert not idesc.descriptions_allowed(NoService(), CHAT, feature="meme")

    raw = [make_message(CHAT, "a", "hi", message_id=1), make_photo_message(CHAT, "a", 2)]
    described = await idesc.describe_history(Ctx(), raw, feature="meme")
    assert idesc.added_descriptions(raw, described)
    off.add(CHAT)
    assert not idesc.descriptions_allowed(Ctx(), CHAT, feature="meme")
    plain = await idesc.describe_history(Ctx(), raw, feature="meme")
    assert plain == raw and not idesc.added_descriptions(raw, plain)
    off.clear()
    await describer.close()
    assert not idesc.descriptions_allowed(Ctx(), CHAT, feature="meme")
