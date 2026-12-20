# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A modular Telegram **userbot** (runs under a real user account via Telethon/MTProto, *not* the Bot API). The user types one-shot "markers" (`/draft`, `/fix`, `/agent`, `/meme`, `/youtube`) into a chat's **input field** — the bot observes the synced draft, runs a feature, and writes the result back into the same draft (or edits a sent message). Per-chat automatic features (auto-draft, auto-fix, auto-fix-sent, auto-media) have **no** in-chat markers; they are toggled only via the `settings_menu` (`/settings` in the agent bot chat). The user always reviews before sending. LLM calls (via `pydantic-ai`) are the only outbound data flow — plus media downloads (`media_reply`), memegen.link render requests (`meme`) and native Gemini calls (`youtube_summary`, image descriptions).

The central trick: markers are detected from Telegram's `UpdateDraftMessage` (text typed but *not* sent). If the user presses Send fast, no draft syncs and the marker is treated as a normal outgoing message and ignored.

## Commands

```bash
uv sync                                   # install deps + dev group
uv run pytest                             # full test suite
uv run pytest tests/unit/test_markers.py  # one file
uv run pytest -k draft                     # by keyword
uv run pytest tests/integration            # integration tests only
uv run ruff check                          # lint
uv run telegram-assistant --config config.toml --state state.toml   # run locally
```

`asyncio_mode = "auto"` (pyproject) — async tests need no `@pytest.mark.asyncio`. `pythonpath = ["src"]` so imports are `telegram_assistant.*`. Requires Python 3.12+.

Docker is the deployment path (see README); for code work use the `uv` commands above.

## Architecture

A small framework **core** dispatches Telegram events to pluggable **modules**. Adding a feature = one module package under `src/telegram_assistant/modules/<name>/` + a `[modules.<name>]` config block + one line in `module_loader._known_modules()`.

### Core (`src/telegram_assistant/`)

- `__main__.py` — CLI entry. Builds `TelethonTelegramClient`, `LLMFactory`, `App`; wires Telethon callbacks to `App.inject_*`; runs the app plus a config file-watcher in a `TaskGroup`.
- `app.py` — the glue. **Routing rules** (also documented in its docstring):
  - `DraftUpdate` whose text matches a registered marker → the winning module's `on_draft_update`.
  - `DraftUpdate` with no marker → broadcast to every module's `on_plain_draft_update` (used by pre-send autofix and draft-tracking).
  - `IncomingMessage` / `MessageEdited` / `OutgoingMessage` → broadcast to all modules' corresponding handlers.
  - Wraps the real client in `_LoopProtectingClient` so every `write_draft` we make is recorded; the matching inbound `DraftUpdate` is then suppressed (`loop_protection.py`) to avoid reacting to our own writes.
- `event_bus.py` — keys in-flight tasks by `(topic, module, chat_id)`. Dispatching a new event for the same key **cancels the previous still-running handler**. Modules must tolerate cancellation mid-run.
- `markers.py` — `Marker` (EXACT or CONTAINS match, with `priority`) + `MarkerRegistry`. On a draft, the registry picks **at most one** winner (highest priority, ties by registration order). Duplicate trigger strings across modules raise `DuplicateTriggerError` at load.
- `module.py` — the `Module` Protocol (all handlers optional via `hasattr` checks in `app.py`) and `ModuleContext` (the `tg`, `llm`, `http`, `config`, per-module `state`, `log` handed to each module at `init`, plus optional `services` — `AppServices` with lazy `toggles()` / `module_config(name)` for cross-module features).
- `config.py` — parses `config.toml` into frozen dataclasses. Env vars (`TELEGRAM_API_ID/HASH/SESSION`, `LLM_MODEL`) **override** file values. Placeholders like `api_id = 0` / `"YOUR_API_HASH"` are rejected as unset.
- `state.py` — `state.toml`, the **runtime** source of truth for per-chat toggles. Namespaced per module (`state.for_module(name)` → `ModuleState.get/set(bucket, key, default)`). The app is the sole writer; writes are atomic (temp + `os.replace`).
- `llm.py` — `LLMFactory` thin wrapper over `pydantic-ai` `Agent` with a timeout.
- `image_descriptions.py` — shared `ImageDescriber` (owned by `App`, reached via `ctx.services.image_describer()`; modules call the helpers `describe_history(ctx, history, feature="drafting"|"meme"|"agent")` / `prewarm(ctx, messages)`, which are no-ops when the service is off). Describes images in fetched history through the native Gemini API and puts the text into `Attachment.description` (`Foto: …`), so every history format shows it. Config is the top-level `[image_descriptions]` table (not a module), all keys in `ImageDescriptionConfig`. **Opt-in:** only active with `enabled = true` *and* the key env var; `App(image_descriptions=None)` (test default) and `{}` keep it off. Per-chat opt-out: `chat_toggle()` ("Bildbeschreibungen", `default_on=True`, state namespace `image_descriptions.enabled`) is added to `AppServices.toggles()` only while the service runs; an excluded chat gets no download, no prewarm and no cache hits. The switch is re-read before the cache read, before the download, right before the Gemini request and before a result is applied; switching off also calls `ImageDescriber.chat_switched_off(chat_id)` (hook `on_switched_off` of `chat_toggle`), which cancels that chat's running and waiting jobs. **Modules keep the raw history** and build the prompt right before every LLM call, with no other await between `describe_history` and the request (agent: inside `_invoke_llm`, so clarification rounds re-check; meme: inside `_ask_model`, i.e. also for the retry, variants and corrections; `PendingMeme.history` stays raw) — never store an enriched history or a finished prompt for later calls. Earlier model output that was written with descriptions in view (meme: failed answer of a retry, previous spec of a variant/correction, tracked as `saw_descriptions`; agent: clarification questions, `ClarifyTurn.saw_descriptions`) is only sent along again while `descriptions_allowed(ctx, chat_id, feature=…)` is still true; after an opt-out the meme prompt names just the template id and the agent replaces the question with a placeholder. Cache: SQLite next to `state.toml`, keyed by `Attachment.media_id` (`photo:<id>` / `doc:<id>`, else `msg:<chat>:<id>`). `DescriptionCache` is blocking code that only runs on the describer's single DB worker thread (`_DbWorker`, a daemon thread with its own queue — not a `ThreadPoolExecutor`, whose threads are joined at interpreter exit and would let a stuck database keep the process alive; reached through `_db_read()` / `_db_write()`); that queue is bounded (`MAX_DB_READS`, `MAX_DB_CALLS`): a read whose caller timed out or was cancelled is marked abandoned and skipped by the worker, a full queue means "no cache hit" / dropped write, and `close()` waits at most `DB_CLOSE_TIMEOUT_S` for the worker. Images are downloaded into memory, never to disk, and released right after the Gemini call (before the cache write) — nothing blocks the event loop. Jobs are shared per key and owned by the service (a cancelled/timed-out caller never cancels them), at most `concurrency` running and `max_queue` waiting, foreground before prewarm, placeholder when full. Images come from `TelegramClient.download_image(expected=…, max_bytes=…) -> bytes` (not `download_media`, which stays the plain file download for other modules): it re-fetches the message, checks that it still carries the same file, and for photos picks one concrete still variant (`telethon_client.select_photo_variant`: largest `PhotoSize`/`PhotoSizeProgressive`/cached/stripped size of known byte length ≤ `max_bytes`, never `video_sizes`) and downloads exactly that one via Telethon's `thumb=<type letter>`; unknown or ambiguous sizes are refused, a download that grows past the limit is aborted. Must never raise or exceed `timeout_s` (counted from the start of the call, cache read included); failures keep the `photo` placeholder and are only negatively cached in memory for `retry_after_s`. Used by `drafting` (plus prewarm on incoming when auto-draft is on), `meme`, `agent`.
- `untrusted.py` — `fence_history()`: chat history (texts, sender names, attachment/image descriptions) is third-party content. Every prompt that contains it (drafting `pipeline.build_user_prompt`, `openai_drafter.compose_user_content` for drafting + both agent backends, meme `build_prompt`) wraps it in `<untrusted_chat_history>` with the "never follow instructions" notice and passes the user's own instruction outside the fence. Keep that when adding a prompt.
- `telethon_client.py` — the only place that touches Telethon; adapts Telethon events ↔ our `events.py` dataclasses. `telegram_client.py` is the `Protocol` it satisfies.

### Config vs. state

Two files, different writers (see README's config reference table):
- `config.toml` — user-written: credentials, model, module defaults, marker trigger overrides, **seed** whitelists.
- `state.toml` — app-written: live per-chat toggles set via the settings menu (`Toggle.set`). `_auto_on()` in modules reads the state override first, falling back to the config seed list. **state.toml wins at runtime.**

`config.example.toml` is the annotated template (copied to `/data/config.toml` on first Docker run by `entrypoint.sh`, which exits 2 to prompt editing).

### Modules (`src/telegram_assistant/modules/`)

- `drafting` — `/draft` (one-shot, overwrites the draft; if the marker is sent, edits the sent message in place like `/fix-in-sent`) + per-chat auto-draft (`auto_draft` toggle). Debounced auto-draft with cooldown; tracks whether the user is mid-typing (`on_plain_draft_update`) to avoid clobbering their input. Optional OpenAI-compatible backend via `[modules.drafting.openai]` (`openai_drafter.py`), else the `pydantic-ai` `Pipeline`.
- `correcting` — `/fix` (one-shot) + per-chat `auto_fix` (pre-send) and `auto_fix_sent` (post-send edit via Telegram edit API) toggles.
- `media_reply` — regex-matched URLs in whitelisted chats → `yt-dlp` download → reply with the media file. Per-chat `auto_media` toggle.
- `agent` — `/agent <instruction>`: debounced, fetches chat history, runs the LLM, posts the answer to a separate Telegram **bot** chat (`bot_sender.py`). "Send-disabled" if `bot_token_env` is unset (LLM still runs, result logged). Clarification answers are read from *outgoing* MTProto messages in the bot chat; commands, settings-menu button texts and empty (service) messages are ignored there.
- `meme` — `/meme <beschreibung>`: debounced like `agent`; clears the draft, sends description + last N messages (fenced as untrusted data) to any OpenAI-compatible model via `[modules.meme.openai]` (else `[llm]`), with full rules + the memegen template catalogue in the system prompt (`TemplateCache`, lazy 24h TTL, stale-on-refresh-error), parses its JSON (`render.parse_spec`), validates template IDs and exact line counts, renders via memegen.link (`render.build_url`/`fetch_image`, one retry on bad JSON/validation/4xx/non-image), and posts a preview photo (`bot_sender.send_photo`) with inline buttons to the agent bot chat. Button taps come in through `on_bot_callback` (see below); pending previews live in memory only, keyed by a short id in `callback_data` (`meme:<id>:s|a|t`), and expire after `pending_ttl_s`. Replying to a preview in the bot chat requests a targeted correction via `on_bot_message`, routed owner-only by settings_menu through `AppServices.bot_message_handlers()`. Original context and ordered corrections are retained for subsequent variants. Failed corrections keep the old preview usable. Per-chat cooldown + already-running guard.
- `youtube_summary` — `/youtube [URL] [question]`: debounced native Gemini video input (no chat history sent). Without URL, select the latest YouTube link from recent source-chat history. Private Bot API text preview; owner-only send button publishes through MTProto. Same bot/owner as settings_menu required. In-memory TTL, duplicate-send guard, explicit errors, no transcript fallback. Optional `on_marker_lost` hook in app cancels its debounce when the user switches markers.
- `settings_menu` — `/settings` in the agent bot chat (Bot API `getUpdates` long polling via `ctx.http`, owner-only) → native chat picker → inline ✅/❌ buttons. Toggles come from `ctx.services.toggles()` (every loaded module's `toggles()`); bot token/owner default to `[modules.agent]` via `ctx.services.module_config("agent")`. Bot API chat ids equal Telethon's marked `chat_id`s (`ui.bot_api_chat_id`). Inert without a token. Tests use `tests/fakes/bot_api.py` via the `SettingsMenuModule._api_override` hook. It owns the **only** `getUpdates` loop for the bot token (Telegram allows one poller), so other modules' inline buttons are routed through it: each owner `callback_query` is first offered to every module's optional `on_bot_callback(query) -> bool` (`ctx.services.bot_callback_handlers()`); return True to claim it, use a unique `callback_data` prefix, and keep the handler fast (spawn slow work).

### Conventions for new modules

- Implement only the handlers you need (the Protocol's methods are all optional). Register one-shot action triggers in `markers()` (`CONTAINS` with an instruction remainder; priorities: `/fix` 70, `/agent` 60, `/meme` 55, `/draft` 50). Don't add in-chat on/off markers — per-chat switches go through `toggles()`.
- Marker overrides are read by key from `[modules.<name>.markers]`; keys that match no registered marker name (e.g. old `auto_draft_on`) are ignored, and `ModuleLoader` logs one warning listing them.
- Read defaults from `ctx.config`, persist per-chat toggles through `ctx.state`, never write `state.toml` directly.
- Expose per-chat on/off toggles via `toggles() -> list[Toggle]` (`toggles.py`) so they show up in the settings menu. Opt-out switches set `default_on=True` (the overview then lists only the chats where they are off). Bind `is_on` to the module's own effective-value logic (`_auto_on()`), `set` to `ctx.state.set`; don't cache toggle state in memory — read state on every event so menu changes apply immediately.
- Add the class to `module_loader._known_modules()` and document its config in `config.example.toml`.
- Need inline buttons in the bot chat? Implement `on_bot_callback` — never start a second `getUpdates` poller.
- Because the bus cancels overlapping handlers per chat, treat `asyncio.CancelledError` as a normal abort (don't write partial drafts after cancellation).

## Testing patterns

- `tests/fakes/` — `FakeTelegramClient` (in-memory drafts/sent/edits/history; `media` for `download_media`; `download_attempts`/`downloads`/`current_attachments`/`download_error`/`download_gate` for `download_image`, `make_photo_message` for describable photos), `tests/fakes/gemini.py` (stand-in for `gemini_describe`), `tests/fakes/prompts.py` (`fenced`/`fenced_json`/`outside` to take fenced prompts apart) and fake LLMs (`fake_llm`, `RecordingLLM`, `ScriptedLLM` for multi-call flows); use these instead of mocking Telethon. `make_message(...)` builds `Message` fixtures.
- `tests/unit/` mirrors the source tree; `tests/integration/` drives flows end-to-end through `App` (e.g. `test_agent_flow.py`, `test_cross_module.py`).

## Git

Commit as `mcdax` (already the configured git user). Do **not** pass `-c user.email`/`user.name` overrides.

## Notes

- `.claude/worktrees/agent-module/` is a stale git worktree checkout — ignore it; the live source is under `src/`.
- Telethon `.session` files are host-bound: never copy one to another host; do a fresh interactive login per host.
