# Prioritized Fix Plan & Checklist (`llm`)

Derived from [docs/audit/2026-12-11/repo-audit.md](file:///Users/krish/Developer/LLM/docs/audit/2026-12-11/repo-audit.md) and your inline comments. Items you marked as low concern (`uv_build` font exclusion, `gui.log` / `redlib.log` / `README.md` permissions, and mobile sidebar layout) are omitted from active work.

---

## Phase 1: Tooling, Typecheck Baseline & Packaging Hygiene

Establish a green check baseline before touching application behavior.

- [x] **Fix failing typecheck baseline (**`pyrefly` **and** `ty`**)**
    - Fix `GatedClient` method override in [conftest.py](file:///Users/krish/Developer/LLM/tests/conftest.py#L119) (subclass `FakeCompletions` instead of assigning `self.completions.create`).
    - Narrow `runs.get(chat_id)` before accessing `.owner` in [test_gui_app.py](file:///Users/krish/Developer/LLM/tests/test_gui_app.py#L577-L585).
    - Define a lightweight client `Protocol` on [ChatSession](file:///Users/krish/Developer/LLM/src/llm/chat.py#L227) (or accept `OpenAI | ...`), type `KeyPressEvent` in [repl.py](file:///Users/krish/Developer/LLM/src/llm/repl.py#L294-L299), type `ReasoningReplay` in [test_chat.py](file:///Users/krish/Developer/LLM/tests/test_chat.py#L239), use `monkeypatch.setattr` in [test_gui_runs.py](file:///Users/krish/Developer/LLM/tests/test_gui_runs.py#L358), and cast in [conftest.py](file:///Users/krish/Developer/LLM/tests/conftest.py#L206).
    - Remove `permissive-ignores = true` from [pyproject.toml](file:///Users/krish/Developer/LLM/pyproject.toml#L53) while retaining `ty_extensions.AlwaysFalsy` narrowing in [balance.py](file:///Users/krish/Developer/LLM/src/llm/balance.py#L17-L56).
- [x] **Clean up** `pyproject.toml` **and dependency imports**
    - Replace placeholder `description` in [pyproject.toml](file:///Users/krish/Developer/LLM/pyproject.toml#L4).
    - Lower `requires-python` from `>=3.15` to `>=3.14` in [pyproject.toml](file:///Users/krish/Developer/LLM/pyproject.toml#L6) (confirming tests pass; nothing uses 3.15-only syntax).
    - Add `complexipy` to `[dependency-groups].dev` in [pyproject.toml](file:///Users/krish/Developer/LLM/pyproject.toml#L25-L31) and document it in [docs/development.md](file:///Users/krish/Developer/LLM/docs/development.md).
    - Replace `openai._client.OpenAI` with `openai.OpenAI` in [catalog.py](file:///Users/krish/Developer/LLM/src/llm/catalog.py#L21), and replace `httpx._models` / `httpx._client` with public `httpx.Client` / `httpx.Request` / `httpx.Response` in [balance.py](file:///Users/krish/Developer/LLM/src/llm/balance.py#L16), [test_web.py](file:///Users/krish/Developer/LLM/tests/test_web.py#L6-L16), and [test_reddit.py](file:///Users/krish/Developer/LLM/tests/test_reddit.py#L14-L15).
    - Remove direct import of undeclared `httpx2` in [test_repl.py](file:///Users/krish/Developer/LLM/tests/test_repl.py#L102) (build a minimal request or use `openai.APIConnectionError` / `OpenAIError`).

---

## Phase 2: Security & Isolation Hardening

- [x] **Enforce** `MAX_BYTES` **incrementally via streaming in** `web.get_guarded`
    - Switch `client.get(current)` to `client.stream("GET", current)` in [web.py](file:///Users/krish/Developer/LLM/src/llm/web.py#L566-L613), checking `Content-Length` before body read and aborting once streamed bytes exceed `MAX_BYTES`.
    - Fix 3xx redirects without a `Location` header falling through to `"too many redirects"`.
- [x] **Prevent DNS rebinding TOCTOU and proxy bypass in** `web.get_guarded`
    - Set `trust_env=False` on `fetch_url`'s `httpx.Client` so `HTTP_PROXY`/`HTTPS_PROXY` cannot bypass IP guards.
    - Pin the validated resolved IP (or verify resolved peer socket IP / custom transport hook) and restrict ports to `{80, 443}` (or document allowed ports).
- [x] **Harden GUI cookie isolation & header parsing**
    - Port-scope cookie name (e.g. `f"llm_gui_{port}"`) and switch to `SameSite=Lax` in [security.py](file:///Users/krish/Developer/LLM/src/llm/gui/security.py#L31) so multiple instances on `127.0.0.1` don't clobber each other and Safari back/cross-site top-level navigations keep the login cookie.
    - Handle duplicate `Host` headers (reject) and duplicate `Cookie` headers (join with `"; "`) in [security.py](file:///Users/krish/Developer/LLM/src/llm/gui/security.py#L65-L68).
        > On cookies, I just want to flag that Chromium and Safari have different behaviours with respect to `SameSite=Strict`. If in the middle of a session on GUI I navigate to a different domain and back, Safari drops the login cookie, causing the GUI's address to load a "Forbidden" page. This is not an issue in Chrome, only in Safari. If this comes up, one option to address this would be to change the cookie to SameSite=Lax would stop the Forbidden page, which loosens the protection slightly, so there is a trade-off here, but a relatively minor one.
    - Clean up `ENV_KEYS` in a `finally:` block in [launch.py](file:///Users/krish/Developer/LLM/src/llm/gui/launch.py#L50-L63).
- [x] **Sanitize filesystem path segments in catalog & evals**
    - Validate `provider_name` in [catalog.py](file:///Users/krish/Developer/LLM/src/llm/catalog.py#L93-L94) and `task.id` in [runner.py](file:///Users/krish/Developer/LLM/src/llm/evals/runner.py#L201) against `/` and `..` traversal.

---

## Phase 3: Core Engine, Concurrency & Tools (`chat.py`, `delegate.py`, `tools.py`, `repair.py`, `ledger.py`, `registry.py`)

- [x] **Make** `ChatSession` **stream interruptions safe and budget/usage tracking accurate (**`chat.py`**,** `delegate.py`**)**
    - Prevent [round](file:///Users/krish/Developer/LLM/src/llm/chat.py#L462-L477) from appending empty assistant messages or partial/incomplete `tool_calls`, and ensure early stream exit during `_run_tools` answers or rolls back unrun calls inside `ChatSession` itself (so CLI/library sessions aren't corrupted on `Ctrl-C`).
    - Wrap `yield from self._turn()` in `try...finally:` in [stream](file:///Users/krish/Developer/LLM/src/llm/chat.py#L353-L355) so `last_events` always merges `self.tools.events`.
    - When `tool_choice="none"` on the final round is ignored by a model ([chat.py](file:///Users/krish/Developer/LLM/src/llm/chat.py#L392-L398)), ensure the turn still ends with an assistant message (or explicit fallback answer/notice) rather than leaving `role: "tool"` last.
    - Exclude unrun over-budget calls from `last_events["calls"]` / `["failed"]` in [run_tools](file:///Users/krish/Developer/LLM/src/llm/chat.py#L522-L551).
    - Handle `stream_options={"include_usage": True}` (or safer per-round usage tracking without double-counting repeated chunk usage), handle `fragment.index is None` in [collect_tool_calls](file:///Users/krish/Developer/LLM/src/llm/chat.py#L636-L638), default `turn` to `-1` in [payload](file:///Users/krish/Developer/LLM/src/llm/chat.py#L313-L320), and address live-streamed leaked call text.
    - Stop offering `record` to sub-agents ([ToolBox.child](file:///Users/krish/Developer/LLM/src/llm/tools.py#L172-L175) / sub-agent prompt) so sub-agents don't waste tool budget on discarded notes.
    - Clean up [label](file:///Users/krish/Developer/LLM/src/llm/delegate.py#L284-L287) duplicate parse and add `[label]` prefix to refused/errored `tool_result` deltas in [delegate.py](file:///Users/krish/Developer/LLM/src/llm/delegate.py#L141-L148).
- [x] **Fix** `ToolBox` **deduplication, caching, concurrency & validation (**`tools.py`**)**
    - Normalize call keys using `inspect.signature(tool.run)` bound with defaults, shared `web.normalize_url`, and recursive `list`/`dict` normalization.
    - Bypass `HOST_BLOCK_LIMIT` when `fetch_url(offset=...)` or `find_in_page` targets a URL already in `Pages`; count Reddit `GIVE_UP` blocks across `reddit.com`/`redd.it` hosts.
    - Prevent concurrent sub-agents from duplicating/overwriting identical uncached calls in [dispatch](file:///Users/krish/Developer/LLM/src/llm/tools.py#L271-L296) (per-key in-flight coordination).
    - Validate integer/string types cleanly with `ToolInputError` in built-in tools (rejecting `bool` for `int`); stop `record` from resetting `_searches` streak; fix `Tool.usage()` `_example()` for `array`/`object`.
- [x] **Fix** `repair.py` **edge cases**
    - Replace greedy `.*` in `_trailing`'s `spelled` regex; verify JSON-serializability after `ast.literal_eval`; support fenced double-encoded strings and repaired bare trailing JSON; normalize hyphens symmetrically in `canonical_name`.
- [x] **Fix** `ledger.py` **edge cases**
    - Reject non-string finding/source and empty `status=""`; fix `"added 0 to do"` for existing items and blank `"  -  (source)"` formatting; bound total size in `render(compact=True)`; avoid taking only a short heading line in `_from_report`.
- [x] **Improve** `registry.py` **config &** `.env` **handling**
    - Keep not reading `.env` (managed by `mise`) and remove `(or in .env)` from `MissingAPIKeyError` in [registry.py](file:///Users/krish/Developer/LLM/src/llm/registry.py#L99-L100).
    - Add strict pure-Python TOML validation (check string/table types cleanly raising `LLMError`, error on missing explicit `$LLM_CONFIG`, detect alias cycles with explicit `LLMError`, and support `[providers.<name>.reasoning_replay]` in `config.toml`).

---

## Phase 4: Web, Reddit & Catalog (`web.py`, `reddit.py`, `catalog.py`)

- [x] `web.py` **extraction, backend resilience & URL handling**
    - Reject/describe non-text binary `Content-Type` responses (`application/pdf`, `image/*`, `application/octet-stream`).
    - Improve `html_to_text` to retain `<a href>` link targets and `<pre>` indentation.
    - Catch JSON decode errors and handle `null` result fields in search backends inside `live_search`.
    - Support DuckDuckGo `/l/?uddg=` / `//...` links and respect `count`.
    - Reject negative `offset` in `window()` and punctuation-only queries in `find_passages()`; reuse pooled `httpx.Client` where appropriate.
- [x] `reddit.py` **parsing & resilience**
    - Use `urljoin(_SITE, href)` in `_RedlibParser` so external links aren't prefixed with `https://www.reddit.com`.
    - Distinguish connection errors from request timeouts in `_try_redlib` so slow Reddit responses don't wait 20s twice.
    - Enforce non-empty output after `reddit.read` in `web.live_read`; make `_via_feed`'s wait interruptible on cancel; use `trust_env=False` for loopback Redlib checks; key `_launched` by base URL.
- [x] `catalog.py` **atomic caching**
    - Write cache via temp + `replace()` and cache empty `[]` results (or short negative TTL).

---

## Phase 5: Chat GUI Backend & Frontend (`src/llm/gui/`)

- [x] **Backend concurrency, performance & persistence (**`app.py`**,** `meter.py`**,** `runs.py`**,** `store.py`**,** `launch.py`**)**
    - Move `BalanceMeter.switch()` off the `POST /reply` critical path and release `_lock` during network reads; write `meter.json` atomically; track `.spent` in memory / avoid re-parsing full `.jsonl` every 15s on `/cost`.
    - Add per-chat lock in `ChatStore._append` and lock `ChatStore._seen`; lock `Hub` across `put_settings`/`reconfigure`/`reply`; lock `RunManager.adopt` and evict finished `ChatRun`s, stale `_beats`, and inactive `Hub._sessions`.
    - Reject non-finite `temperature` (`allow_nan=False` in `_line()`); tolerate leading blank line / damaged initial `settings` line on load; preserve partial assistant `content`/`reasoning` when dropping incomplete tool calls on crash; handle rare `create()` ID collision; avoid double `Registry.load()` in `launch.py`; decide whether to persist `notice`/`usage`/`error` events to `.jsonl`.
- [x] **Frontend correctness & accessibility (**`index.html`**,** `app.js`**,** `style.css`**)**
    - Fix Settings dialog alias/bare-model prefix mangling; change `#set-temperature` to `step="any"`; allow custom typed model/alias entry (plus filtering) even when `/models` returns a list.
    - Track live tool calls by call index/ID or queue in `Turn` so parallel sub-agent `tool_call` / `tool_result` events pair properly; update live `.answer` on `recovered`/`corrected` notices; fix `closeThinking()` `"Thinking · "` on 0s and `/attach` timing; cancel pending rAF in `closeAnswer()`.
    - Add stale-response token to `openChat(id)` and persist the user message before launching the worker thread; flush remaining buffer in `readEvents()`; fix negative `money()` formatting (`-$1.50`).
    - Make sidebar `.chat-item` keyboard-accessible (`<button>` / `tabindex`) and keep `.del` keyboard-focusable (`opacity: 0` + `:focus-within` instead of `visibility: hidden`); add `Alt+Enter` to the composer hint.

---

## Phase 6: Evals (`src/llm/evals/`)

- [x] **Runner & cassette robustness**
    - Fix `if budget is not None:` in [runner.py](file:///Users/krish/Developer/LLM/src/llm/evals/runner.py#L194) and `min=1` on `--budget`.
    - Validate `data.get("task")` type, reject duplicate task IDs, fix `missed` deduplication by check name, show `run.error` in `detail`, and include sub-agent totals in `totals`.
    - Catch corrupt cassette JSON into `SuiteError` in [cassette.py](file:///Users/krish/Developer/LLM/src/llm/evals/cassette.py#L47) and share `web.normalize_url`.
- [x] **Strengthen** `research.toml` **checks**
    - Split `re-flags` short name vs inline letter into separate checks; add a check for the non-MIT answer in `package-licenses` and relax brittle single-line regexes.

---

## Phase 7: CLI, REPL & Picker (Lower Priority)

- [x] **Harden** `cli.py`**,** `repl.py`**, and** `ui.py`
    - Wrap `Registry.load()` with `_die` in all CLI commands; print `_die` errors to `stderr`; emit notices/tool calls to `stderr` under `ask --markdown`; validate `--port` (`1..65535`) and `fetch --chars` (`>= 1`).
    - Catch `LLMError`/`OSError` inside `repl._run_command`; use `markup=False` in `_cmd_history`/`_cmd_system` and display `tool_calls` in `/history`; validate finite `/temp` with show/unset support; preserve `Pages`/`_Memory` across `/web` toggle (or clarify); show depth in `_banner`.
    - Fix `ui.pick_model` free-text fallback prepending `picked.name/` onto aliases; keep `use_shortcuts=False` in `_select` fallback.

---

## Phase 8: Tests & Documentation

- [x] **Expand test suite**
    - Add unit tests for [catalog.py](file:///Users/krish/Developer/LLM/src/llm/catalog.py), [ui.py](file:///Users/krish/Developer/LLM/src/llm/ui.py), streaming `MAX_BYTES` in [test_web.py](file:///Users/krish/Developer/LLM/tests/test_web.py), and core CLI error/flag handling in [test_cli.py](file:///Users/krish/Developer/LLM/tests/test_cli.py).
    - Add fast JS logic unit tests (`node --test`), headless `playwright.webkit` E2E tests for routine runs, and opt-in `selenium` + `safaridriver` smoke tests under a `@pytest.mark.safari` marker for real macOS Safari coverage.
- [x] **Sync documentation**
    - Update [README.md](file:///Users/krish/Developer/LLM/README.md) (`.env` behavior, hardcoded Kimi/prefix rules, `ask --markdown` stderr behavior, `fallback_key`, `meter.json` & eval default paths, `/m`/`/quit`/`/?`), [repl.py](file:///Users/krish/Developer/LLM/src/llm/repl.py#L262-L274) `_HELP`, [docs/web-access.md](file:///Users/krish/Developer/LLM/docs/web-access.md#L85), and [2026-10-18-chat-gui-design.md](file:///Users/krish/Developer/LLM/docs/superpowers/specs/2026-10-18-chat-gui-design.md).

---

## Phase 9: Cognitive Complexity Cleanup (`complexipy`)

Split functions currently above `complexipy`'s default threshold (15) into well-named helpers (re-checking after earlier phases refactor several of them):

- [x] `ChatSession._turn` (19) and `ChatSession._run_tools` (16) in [chat.py](file:///Users/krish/Developer/LLM/src/llm/chat.py)
- [x] `cli.eval_` (36) in [cli.py](file:///Users/krish/Developer/LLM/src/llm/cli.py)
- [x] `evals.runner.report` (16) in [runner.py](file:///Users/krish/Developer/LLM/src/llm/evals/runner.py)
- [x] `gui.store._parse` (16) in [store.py](file:///Users/krish/Developer/LLM/src/llm/gui/store.py)
- [x] `Ledger.apply` (22) in [ledger.py](file:///Users/krish/Developer/LLM/src/llm/ledger.py)
- [x] `_RedlibParser.handle_starttag` (19) in [reddit.py](file:///Users/krish/Developer/LLM/src/llm/reddit.py)
- [x] `repair._trailing` (17) in [repair.py](file:///Users/krish/Developer/LLM/src/llm/repair.py)
