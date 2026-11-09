"""Convert the Markdown an LLM tends to write into Telegram Bot API HTML.

Telegram does not render Markdown in messages sent without
``parse_mode``, so ``**bold**`` and backticks show up literally. Its
MarkdownV2 mode rejects most unescaped punctuation, so we translate the
common subset into ``parse_mode="HTML"`` instead:

- fenced code blocks -> ``<pre>``, inline code -> ``<code>``
- ``**bold**`` / ``__bold__`` and ``# headings`` -> ``<b>``
- ``[label](https://url)`` -> ``<a href>``
- ``- item`` / ``* item`` bullets -> ``• item``

Single ``*italic*`` is left alone: too easily confused with a stray
asterisk. Bold around code is dropped because Telegram forbids nesting
other entities with ``code``/``pre``. Everything else is HTML-escaped;
callers should still fall back to plain text if Telegram rejects it.
"""
from __future__ import annotations

import html
import re

# A language tag only counts when the line ends right after it.
_FENCE_RE = re.compile(r"```(?:[\w+-]*\n)?(.*?)```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
# URLs may contain one level of balanced parentheses (Wikipedia style).
_LINK_RE = re.compile(r"\[([^\]\n]+)\]\((https?://(?:[^\s()]|\([^\s()]*\))+)\)")
_BOLD_RE = re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*|__(?=\S)(.+?)(?<=\S)__")
_HEADING_RE = re.compile(r"^#{1,6}\s+(.+?)\s*#*\s*$")
_BULLET_RE = re.compile(r"^(\s*)[-*]\s+")

# Private-use characters mark placeholders; they never occur in LLM output.
_PH_OPEN, _PH_CLOSE = "", ""
_PH_RE = re.compile(f"{_PH_OPEN}(\\d+){_PH_CLOSE}")
_BOLD_MARKERS_RE = re.compile(r"\*\*|__")
_CODE_TAG_RE = re.compile(r"</?(?:code|pre)>")


def markdown_to_telegram_html(text: str) -> str:
    # Placeholder characters in the input itself would corrupt restoration.
    text = text.replace(_PH_OPEN, "").replace(_PH_CLOSE, "")
    stash: list[str] = []

    def keep(fragment: str) -> str:
        stash.append(fragment)
        return f"{_PH_OPEN}{len(stash) - 1}{_PH_CLOSE}"

    # Code first, so its content is escaped but never reformatted.
    text = _FENCE_RE.sub(
        lambda m: keep(f"<pre>{html.escape(m.group(1).rstrip("\n"), quote=False)}</pre>"),
        text,
    )
    text = _INLINE_CODE_RE.sub(
        lambda m: keep(f"<code>{html.escape(m.group(1), quote=False)}</code>"), text
    )
    def link(m: re.Match[str]) -> str:
        # Telegram can't nest code in a link: keep the label text only.
        label = _PH_RE.sub(
            lambda p: _CODE_TAG_RE.sub("", stash[int(p.group(1))]),
            html.escape(m.group(1), quote=False),
        )
        return keep(f'<a href="{html.escape(m.group(2))}">{label}</a>')

    text = _LINK_RE.sub(link, text)

    lines = []
    for line in html.escape(text, quote=False).split("\n"):
        heading = _HEADING_RE.match(line)
        if heading:
            line = _bold(_BOLD_MARKERS_RE.sub("", heading.group(1)), stash)
        else:
            line = _BULLET_RE.sub(r"\1• ", line)
        lines.append(line)
    text = "\n".join(lines)

    text = _BOLD_RE.sub(lambda m: _bold(m.group(1) or m.group(2), stash), text)
    return _PH_RE.sub(lambda m: stash[int(m.group(1))], text)


def _bold(body: str, stash: list[str]) -> str:
    """Wrap in <b> unless the body holds code, which Telegram can't nest."""
    for m in _PH_RE.finditer(body):
        if stash[int(m.group(1))].startswith(("<code>", "<pre>")):
            return body
    return f"<b>{body}</b>"
