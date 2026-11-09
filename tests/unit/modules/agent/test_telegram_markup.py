"""Tests for the Markdown -> Telegram HTML conversion and protocol parsing."""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import aiohttp

from telegram_assistant.events import DraftUpdate
from telegram_assistant.markers import MarkerMatch
from telegram_assistant.modules.agent.module import AgentModule, _split_protocol
from telegram_assistant.modules.agent.telegram_markup import markdown_to_telegram_html
from tests.fakes.llm import fake_llm
from tests.unit.modules.agent.test_module import _ctx

# ---------- markdown_to_telegram_html ----------

def test_bold_code_and_bullets():
    md = "Im Kalender (`personal`) auf **Fr 13.11.** verschoben.\n- **Vorher:** x\n* Jetzt: y"
    assert markdown_to_telegram_html(md) == (
        "Im Kalender (<code>personal</code>) auf <b>Fr 13.11.</b> verschoben.\n"
        "• <b>Vorher:</b> x\n• Jetzt: y"
    )


def test_escapes_html_and_leaves_code_unformatted():
    md = "a < b & **c** `x **y** <z>`"
    assert markdown_to_telegram_html(md) == (
        "a &lt; b &amp; <b>c</b> <code>x **y** &lt;z&gt;</code>"
    )


def test_fenced_block_heading_and_link():
    md = "## Ergebnis\n```bash\necho <hi>\n```\n[Doku](https://example.com/a?b=1&c=2)"
    assert markdown_to_telegram_html(md) == (
        "<b>Ergebnis</b>\n<pre>echo &lt;hi&gt;</pre>\n"
        '<a href="https://example.com/a?b=1&amp;c=2">Doku</a>'
    )


def test_stray_asterisks_stay_literal():
    assert markdown_to_telegram_html("3 * 4 = 12, *kursiv*") == "3 * 4 = 12, *kursiv*"


def test_bold_around_code_is_dropped():
    # Telegram rejects other entities nested with code.
    assert markdown_to_telegram_html("**`x`** und # nein") == "<code>x</code> und # nein"
    assert markdown_to_telegram_html("# Teil **`a`**") == "Teil <code>a</code>"


def test_fence_without_newline_keeps_content():
    assert markdown_to_telegram_html("```hello```") == "<pre>hello</pre>"


def test_placeholder_chars_in_input_are_removed():
    assert markdown_to_telegram_html("a\ue0000\ue001 `b`") == "a0 <code>b</code>"


def test_code_inside_link_label_becomes_plain_text():
    # Telegram rejects code nested in a link.
    assert markdown_to_telegram_html("[`x<y`](https://e.com)") == (
        '<a href="https://e.com">x&lt;y</a>'
    )


def test_link_with_parentheses_in_url():
    md = "[wiki](https://en.wikipedia.org/wiki/F_(m))."
    assert markdown_to_telegram_html(md) == (
        '<a href="https://en.wikipedia.org/wiki/F_(m)">wiki</a>.'
    )


# ---------- _split_protocol ----------

def test_split_protocol_drops_preamble_before_answer():
    out = "Termin angepasst, jetzt synchronisiere ich.\n\nANSWER: Erledigt.\n- Punkt"
    assert _split_protocol(out) == ("ANSWER:", "Erledigt.\n- Punkt")


def test_split_protocol_clarify_and_missing_prefix():
    assert _split_protocol("  CLARIFY: Welcher Tag?") == ("CLARIFY:", "Welcher Tag?")
    assert _split_protocol("Nur Text") == ("ANSWER:", "Nur Text")


def test_split_protocol_ignores_prefix_inside_code_fence():
    out = "Beispiel:\n```\nCLARIFY: foo\n```\nfertig"
    assert _split_protocol(out) == ("ANSWER:", out)
    same_line = "Beispiel: ```x```\nCLARIFY: Welcher Tag?"
    assert _split_protocol(same_line) == ("CLARIFY:", "Welcher Tag?")
    fenced_body = "ANSWER: ```py\nprint(1)\n```"
    assert _split_protocol(fenced_body) == ("ANSWER:", "```py\nprint(1)\n```")


# ---------- AgentModule sending ----------

def _http_error(status: int) -> aiohttp.ClientResponseError:
    return aiohttp.ClientResponseError(
        request_info=None, history=(), status=status,
        message="Bad Request", headers=None,
    )


async def _run_agent(tmp_path: Path, monkeypatch, llm_output: str, fake_send) -> None:
    monkeypatch.setenv("AGENT_BOT_TOKEN", "tok")
    mod = AgentModule(send_text=fake_send)
    ctx, tg, _, http = await _ctx(tmp_path)
    ctx.llm = fake_llm(llm_output)
    tg.drafts[5] = "/agent go"
    await mod.init(ctx)
    match = MarkerMatch(module="agent", marker=mod.markers()[0], remainder="go")
    await mod.on_draft_update(DraftUpdate(chat_id=5, text="/agent go"), match)
    await asyncio.sleep(0.2)
    await http.close()


async def test_answer_sent_as_html_without_preamble(tmp_path: Path, monkeypatch):
    sent: list[dict] = []

    async def fake_send(http, token, *, chat_id, text, parse_mode=None):
        sent.append({"text": text, "parse_mode": parse_mode})
        return 1

    await _run_agent(tmp_path, monkeypatch, "Ich prüfe.\nANSWER: **Fertig**", fake_send)
    assert sent == [{"text": "<b>Fertig</b>", "parse_mode": "HTML"}]


async def test_html_rejected_falls_back_to_plain_text(
    tmp_path: Path, monkeypatch, caplog
):
    sent: list[dict] = []

    async def fake_send(http, token, *, chat_id, text, parse_mode=None):
        if parse_mode:
            raise _http_error(400)
        sent.append({"text": text, "parse_mode": parse_mode})
        return 1

    with caplog.at_level(logging.WARNING):
        await _run_agent(tmp_path, monkeypatch, "ANSWER: **Fertig**", fake_send)
    assert sent == [{"text": "**Fertig**", "parse_mode": None}]
    assert "plain text" in caplog.text


async def test_non_400_error_does_not_resend(tmp_path: Path, monkeypatch):
    calls: list[str | None] = []

    async def fake_send(http, token, *, chat_id, text, parse_mode=None):
        calls.append(parse_mode)
        raise _http_error(502)

    await _run_agent(tmp_path, monkeypatch, "ANSWER: **Fertig**", fake_send)
    assert calls == ["HTML"]
