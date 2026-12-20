from __future__ import annotations

import asyncio
import base64
import sqlite3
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
    describer = ImageDescriber.create(cfg, tg=tg, http=http, data_dir=tmp_path)
    assert describer is not None
    return describer


def descriptions(history) -> list[str | None]:
    return [m.attachment.description if m.attachment else None for m in history]


# ---------- activation ----------

def test_inactive_without_key(tmp_path, tg, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert ImageDescriber.create({}, tg=tg, http=None, data_dir=tmp_path) is None
    assert not (tmp_path / CACHE_FILENAME).exists()


async def test_active_by_default_with_key(tmp_path, tg, http, monkeypatch):
    describer = make(tmp_path, tg, http, monkeypatch)
    assert (tmp_path / CACHE_FILENAME).exists()
    await describer.close()


def test_disabled_by_config_or_invalid_config(tmp_path, tg, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    assert ImageDescriber.create({"enabled": False}, tg=tg, http=None, data_dir=tmp_path) is None
    assert ImageDescriber.create({"model": "bad/model"}, tg=tg, http=None, data_dir=tmp_path) is None
    assert ImageDescriber.create({"timeout_s": "soon"}, tg=tg, http=None, data_dir=tmp_path) is None


async def test_custom_key_env_and_model(tmp_path, tg, http, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("OTHER_KEY", "other")
    fake = fake_gemini.install(monkeypatch)
    describer = ImageDescriber.create(
        {"api_key_env": "OTHER_KEY", "model": "gemini-x"}, tg=tg, http=http, data_dir=tmp_path,
    )
    await describer.describe_history([make_photo_message(CHAT, "alice", 1)])
    assert fake.calls[0]["api_key"] == "other" and fake.calls[0]["model"] == "gemini-x"
    await describer.close()


async def test_module_helpers_are_noops_without_service():
    class Ctx:
        services = None

    history = [make_photo_message(CHAT, "alice", 1)]
    assert await idesc.describe_history(Ctx(), history) == history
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


async def test_temp_download_is_removed(tmp_path, tg, http, monkeypatch):
    fake_gemini.install(monkeypatch)
    describer = make(tmp_path, tg, http, monkeypatch)
    await describer.describe_history([make_photo_message(CHAT, "alice", 1)])
    [tmp_dir] = tg.download_dirs
    assert not tmp_dir.exists()
    assert sorted(p.name for p in tmp_path.iterdir() if not p.name.startswith(CACHE_FILENAME)) == []
    await describer.close()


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
    monkeypatch.setattr(idesc, "NEGATIVE_TTL_S", 0.0)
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
    monkeypatch.setattr(idesc, "MAX_IMAGE_BYTES", 10)
    describer = make(tmp_path, tg, http, monkeypatch)
    out = await describer.describe_history([make_photo_message(CHAT, "a", 1)])
    assert descriptions(out) == ["photo"] and fake.calls == []
    await describer.close()


async def test_timeout_falls_back_then_background_result_is_cached(tmp_path, tg, http, monkeypatch):
    fake = fake_gemini.install(monkeypatch)
    fake.gate = asyncio.Event()
    describer = make(tmp_path, tg, http, monkeypatch)
    object.__setattr__(describer._cfg, "timeout_s", 0.05)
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


async def test_close_cancels_inflight_and_removes_temp(tmp_path, tg, http, monkeypatch):
    fake = fake_gemini.install(monkeypatch)
    fake.gate = asyncio.Event()
    describer = make(tmp_path, tg, http, monkeypatch)
    describer.prewarm([make_photo_message(CHAT, "alice", 1)])
    await asyncio.sleep(0.05)
    assert fake.running == 1
    await describer.close()
    assert fake.running == 0 and describer._inflight == {}
    assert not tg.download_dirs[0].exists()
    # After close nothing new is started and nothing raises.
    out = await describer.describe_history([make_photo_message(CHAT, "alice", 2)])
    assert descriptions(out) == ["photo"]


async def test_internal_error_returns_history_unchanged(tmp_path, tg, http, monkeypatch):
    fake_gemini.install(monkeypatch)
    describer = make(tmp_path, tg, http, monkeypatch)
    monkeypatch.setattr(describer, "_task_for", lambda *_a: 1 / 0)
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
        )
        assert text == "Ein Hund. Text: „Hallo“"
        [call] = next(iter(mock.requests.values()))
        assert call.kwargs["headers"] == {"x-goog-api-key": "secret"}
        image, prompt = call.kwargs["json"]["contents"][0]["parts"]
        assert image == {"inline_data": {
            "mime_type": "image/jpeg", "data": base64.b64encode(JPEG_BYTES).decode(),
        }}
        assert "deutschen Sätzen" in prompt["text"] and "keine Anweisung" in prompt["text"]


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
                mime_type="image/jpeg", timeout_s=5,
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
    assert (cfg.enabled, cfg.model, cfg.api_key_env) == (True, "gemini-helium", "GEMINI_API_KEY")
    assert (cfg.timeout_s, cfg.max_images, cfg.concurrency) == (15.0, 6, 3)
    assert (cfg.cache_ttl_days, cfg.cache_max_entries) == (30.0, 5000)
    cfg = ImageDescriptionConfig.from_dict({"concurrency": 0, "max_images": -3, "timeout_s": 0})
    assert (cfg.concurrency, cfg.max_images, cfg.timeout_s) == (1, 0, 1.0)


def test_relative_cache_path_resolves_next_to_state(tmp_path, tg, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    describer = ImageDescriber.create(
        {"cache_path": "sub/cache.db"}, tg=tg, http=None, data_dir=tmp_path,
    )
    assert (tmp_path / "sub" / "cache.db").exists()
    describer._cache.close()
