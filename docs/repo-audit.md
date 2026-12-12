<!-- markdownlint-disable ol-prefix -->

# Deep Repository Audit: `llm`

Audited at commit `4eaee32` (`main`). Everything below comes from direct inspection of source, config, docs, build output, and check runs.

---

## 1. Baseline Verification Snapshot

Commands from [AGENTS.md](file:///Users/krish/Developer/LLM/AGENTS.md) and [docs/development.md](file:///Users/krish/Developer/LLM/docs/development.md) run cleanly without modifying the tree:

| Check                    | Result            | Notes                                                                                                                                                                                          |
| ------------------------ | ----------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `uv format --check`      | Pass              | 48 files formatted                                                                                                                                                                             |
| `uv run ruff check`      | Pass              | 0 diagnostics                                                                                                                                                                                  |
| `uv run pyrefly check`   | **Fail (exit 1)** | 3 errors (`13 suppressed`) in [conftest.py](file:///Users/krish/Developer/LLM/tests/conftest.py#L119) and [test_gui_app.py](file:///Users/krish/Developer/LLM/tests/test_gui_app.py#L577-L585) |
| `uv check` (`ty`)        | **Fail (exit 1)** | 2 errors in [test_gui_app.py](file:///Users/krish/Developer/LLM/tests/test_gui_app.py#L577-L585) (advisory per docs)                                                                           |
| `uv run pytest`          | Pass              | 497 passed in 1.79s                                                                                                                                                                            |
| `node --check` on GUI JS | Pass              | [app.js](file:///Users/krish/Developer/LLM/src/llm/gui/static/app.js) and [theme.js](file:///Users/krish/Developer/LLM/src/llm/gui/static/theme.js) parse cleanly                              |

---

## 2. Configuration, Packaging, and Build

### High-impact

1. **Wheel build packages gitignored licensed fonts.**
   [.gitignore](file:///Users/krish/Developer/LLM/.gitignore#L14-L16) explicitly marks `src/llm/gui/static/fonts/` as _"Licensed webfonts for the chat GUI: kept local, never published"_, yet [pyproject.toml](file:///Users/krish/Developer/LLM/pyproject.toml#L34-L36) configures `uv_build` with no exclusions. Running `uv build --wheel` packs all 11 `.woff2` files (~1.25 MB) into the distributed `.whl` (`llm/gui/static/fonts/*`), alongside [vendor/README.md](file:///Users/krish/Developer/LLM/src/llm/gui/static/vendor/README.md).

    > I am not terribly concerned about this one because I have no intention of publishing this repo. It is for my personal use only

2. **Gating typecheck fails on `main`.**
   [AGENTS.md](file:///Users/krish/Developer/LLM/AGENTS.md#L3) and [docs/development.md](file:///Users/krish/Developer/LLM/docs/development.md#L5-L13) declare `uv run pyrefly check` a required check, yet `HEAD` fails with:
    - `Cannot assign to method create` at [conftest.py](file:///Users/krish/Developer/LLM/tests/conftest.py#L119) (`self.completions.create = self._create`).
    - `Object of class NoneType has no attribute owner` at [test_gui_app.py](file:///Users/krish/Developer/LLM/tests/test_gui_app.py#L577) and [test_gui_app.py](file:///Users/krish/Developer/LLM/tests/test_gui_app.py#L585) (`runs.get(chat_id).owner`).
      Even [the research-depth plan](file:///Users/krish/Developer/LLM/docs/superpowers/plans/2026-12-11-research-depth.md#L20) worked around this instead of fixing those 3 lines.
        > Should be fixed

### Smaller configuration / hygiene items

3. **Boilerplate package description.**
   [pyproject.toml](file:///Users/krish/Developer/LLM/pyproject.toml#L4) still reads `description = "Add your description here"`.
    > Should be fixed
4. **Unnecessary `requires-python = ">=3.15"`.**
   [pyproject.toml](file:///Users/krish/Developer/LLM/pyproject.toml#L6) restricts the package to Python 3.15+, even though the newest syntax used (`except A, B:` in [catalog.py](file:///Users/krish/Developer/LLM/src/llm/catalog.py#L104), [repair.py](file:///Users/krish/Developer/LLM/src/llm/repair.py#L100), [store.py](file:///Users/krish/Developer/LLM/src/llm/gui/store.py#L309), [meter.py](file:///Users/krish/Developer/LLM/src/llm/gui/meter.py#L102)) is Python 3.14 (PEP 758), and `.pyc` artifacts in the workspace show it previously ran on 3.14.
    > Oh? I don't use lazy imports anywhere? If so, we can bump it down to 3.14, I don't have strong feelings either way.
5. **Orphaned `complexipy` config & missing `dev` dep.**
   [pyproject.toml](file:///Users/krish/Developer/LLM/pyproject.toml#L39-L40) configures `[tool.complexipy]`, but `complexipy` is absent from `[dependency-groups].dev` and [docs/development.md](file:///Users/krish/Developer/LLM/docs/development.md).
    > Add complexipy to the dev group
6. **Type-checker-specific syntax leaked into runtime code.**
   [balance.py](file:///Users/krish/Developer/LLM/src/llm/balance.py#L17) imports `ty_extensions.AlwaysFalsy` (requiring `# pyrefly: ignore[missing-import]`) so line 56 can annotate `(str & ~AlwaysFalsy) | Literal[""]`, which in turn forces `experimental-syntax = "ignore"` in [pyproject.toml](file:///Users/krish/Developer/LLM/pyproject.toml#L120-L121). A plain `str` annotation avoids both hacks.
    > I prefer Ty's narrowing since it's strictly narrower than `str` because `str` includes subclass instances.
7. **`permissive-ignores = true` masks stale ignores.**
   [pyproject.toml](file:///Users/krish/Developer/LLM/pyproject.toml#L53) suppresses unknown ignore comments in Pyrefly, hiding typos or tool mismatches.
    > We can remove this to be stricter.
8. **Direct import of undeclared transitive dependency.**
   [test_repl.py](file:///Users/krish/Developer/LLM/tests/test_repl.py#L102) imports `httpx2` directly; `httpx2` is only a transitive dependency of `openai>=3.63`, not listed in `pyproject.toml`.
    > Should be fixed.
9. **Private internal imports from third-party SDKs.**
   [catalog.py](file:///Users/krish/Developer/LLM/src/llm/catalog.py#L21) imports `openai._client.OpenAI` instead of `openai.OpenAI`; [balance.py](file:///Users/krish/Developer/LLM/src/llm/balance.py#L16) and [test_web.py](file:///Users/krish/Developer/LLM/tests/test_web.py#L6-L16) / [test_reddit.py](file:///Users/krish/Developer/LLM/tests/test_reddit.py#L14-L15) import `httpx._models` and `httpx._client`.
    > We should use `openai.OpenAI`, but I wasn't able to find public type annotations in place of `httpx._models` and `httpx._client`.
10. **Untracked local artifacts in workspace root.**
    `gui.log` (which contains a raw `/?token=...` URL from a local launch) and `redlib.log` sit in the workspace root (ignored by `*.log`, but noisy). [README.md](file:///Users/krish/Developer/LLM/README.md) also has restrictive `0600` file permissions compared to `0644` elsewhere.
    > I'd say this is fine. I'm not sure I follow why this is an issue? Can you explain why you're concerned about this?

---

## 3. Security & Isolation

> All of these should be fixed

1. **`MAX_BYTES` in `web.get_guarded` is enforced _after_ buffering the entire response in RAM.**
   [web.py](file:///Users/krish/Developer/LLM/src/llm/web.py#L566-L613) calls synchronous `client.get(current)` (not `client.stream("GET", current)`) and only calls `_assert_small_enough(response)` afterward. A server omitting `Content-Length` (chunked transfer) or sending a huge payload allocates the full body in memory before failing. Note [test_web.py](file:///Users/krish/Developer/LLM/tests/test_web.py#L169-L179) only tests a 1-byte body with a spoofed `Content-Length: 99999999` header.
2. **DNS rebinding TOCTOU and proxy bypass in `get_guarded`.**
   [\_assert_public](file:///Users/krish/Developer/LLM/src/llm/web.py#L580-L603) resolves DNS with `socket.getaddrinfo`, then `httpx.Client.get()` performs a second independent DNS lookup (vulnerable to TTL=0 DNS rebinding). Also `httpx.Client` uses default `trust_env=True`, so `HTTP_PROXY`/`HTTPS_PROXY` environment variables route `fetch_url` through a proxy that bypasses local IP checks, and any TCP port (not just 80/443) is allowed.
3. **GUI launch token exposed in process environment & cookie shared across ports.**
    - [launch.py](file:///Users/krish/Developer/LLM/src/llm/gui/launch.py#L50-L56) passes `LLM_GUI_TOKEN` via `os.environ` (visible to other processes of the user via `ps eww`) and never cleans up `ENV_KEYS` when `.serve()` returns.
    - [security.py](file:///Users/krish/Developer/LLM/src/llm/gui/security.py#L31-L94) uses a fixed cookie name `llm_gui` at `Path=/`. Browsers scope cookies by host, not port, so running two `llm gui` instances on different ports overwrites the first instance's cookie and logs it out.
    - [security.py](file:///Users/krish/Developer/LLM/src/llm/gui/security.py#L65-L68) collapses headers into a `dict`, keeping only the last value if duplicate `Host` or `Cookie` headers arrive.
4. **Unsanitized provider/task IDs used in filesystem paths.**
    - [catalog.py](file:///Users/krish/Developer/LLM/src/llm/catalog.py#L93-L94): `_cache_file` builds `cache_dir() / f"{provider_name}.json"` without rejecting `/` or `..` in custom `[providers.<name>]` keys from `config.toml`.
    - [runner.py](file:///Users/krish/Developer/LLM/src/llm/evals/runner.py#L201): `cassettes / f"{task.id}.json"` does not validate `task.id` against path traversal in third-party suite TOMLs.

---

## 4. Architecture & Concurrency

> All of these should be fixed

1. **Interrupted streams leave dangling `tool_calls` in `ChatSession` (CLI/library corruption).**
   In [chat.py](file:///Users/krish/Developer/LLM/src/llm/chat.py#L462-L477), `_round`'s `finally` block unconditionally appends `Message(role="assistant", ..., tool_calls=calls)` even when the stream is closed or errors mid-tool-call streaming (partial JSON arguments, possibly empty `id`/`name`) or before any content arrives (empty assistant message). Furthermore, interrupting `_run_tools` ([chat.py](file:///Users/krish/Developer/LLM/src/llm/chat.py#L517-L531)) mid-batch leaves earlier `tool` results appended without replies for the remaining `calls`. Unlike the GUI's `_answer_unrun_tool_calls()`, `ChatSession` itself does not clean up or answer unrun calls—directly contradicting [chat.py](file:///Users/krish/Developer/LLM/src/llm/chat.py#L344-L345)'s docstring and permanently breaking subsequent turns in `llm chat` after `Ctrl-C`.
2. **Synchronous balance network call blocks `POST /reply` and holds `BalanceMeter._lock`.**
   [app.py](file:///Users/krish/Developer/LLM/src/llm/gui/app.py#L266-L267) calls `hub.meter.switch(account, chat_id)` synchronously inside the reply handler before launching the worker thread, blocking response start for up to 5 seconds (`balance.TIMEOUT`) if Moonshot is slow. Worse, [meter.py](file:///Users/krish/Developer/LLM/src/llm/gui/meter.py#L67-L95) holds `self._lock` _across_ the network call, so a 15-second background `/cost` poll stalls any concurrent `reply()` or `switch()`.
3. **Unprotected concurrent file appends and cache state in `ChatStore`.**
    - [store.py](file:///Users/krish/Developer/LLM/src/llm/gui/store.py#L164-L173) has no per-chat lock. While a chat streams (`ChatRun._flush` calling `append_message`) and the UI polls `/cost` (`BalanceMeter.settle` calling `add_spent`), two threads concurrently run `_ends_mid_line()` and append to the same `.jsonl` file.
    - [store.py](file:///Users/krish/Developer/LLM/src/llm/gui/store.py#L112-L127) reads and reassigns `self._seen` without a lock across `sync_to_thread` handlers.
4. **Race between `put_settings` and `reply` in `Hub`.**
   [app.py](file:///Users/krish/Developer/LLM/src/llm/gui/app.py#L240-L250) checks `hub.runs.get(chat_id)`, mutates the live `ChatSession` inside `hub.reconfigure()` (after releasing `self._lock` at lines 100–104), and _then_ writes settings to disk. A concurrent `reply()` can start a `ChatRun` mid-mutation, and a disk write failure leaves memory and disk out of sync.
5. **Unbounded memory retention in GUI (`Hub` and `RunManager`).**
    - [runs.py](file:///Users/krish/Developer/LLM/src/llm/gui/runs.py#L213-L214): `RunManager._runs` and `_beats` never evict finished `ChatRun` objects (which retain every streamed `events` dict in memory) or stale page owner IDs.
    - [app.py](file:///Users/krish/Developer/LLM/src/llm/gui/app.py#L85-L96): `Hub._sessions` caches every opened chat's `ChatSession` (including up to 256 cached web pages per chat in `Pages`) forever without eviction.
6. **Sub-agents are given the `record` tool and told to use it into a void.**
   [delegate.py](file:///Users/krish/Developer/LLM/src/llm/delegate.py#L239) calls `parent.tools.child()`, which copies all tools including `record` ([tools.py](file:///Users/krish/Developer/LLM/src/llm/tools.py#L172-L175)). Because `child.tools` is truthy, `child.system_prompt()` includes `WEB_PREAMBLE` ([chat.py](file:///Users/krish/Developer/LLM/src/llm/chat.py#L79-L115)), instructing the sub-agent to plan and log notes with `record` and answer from them—even though the sub-agent's `messages` are discarded when it finishes and never merged into the parent's `Ledger`.
7. **Stop / cancellation cannot interrupt blocking I/O or sub-agent HTTP calls.**
   [runs.py](file:///Users/krish/Developer/LLM/src/llm/gui/runs.py#L128-L134) checks `self._cancel` only between yielded deltas. When a turn is blocked inside `httpx` (20s timeout), Redlib startup (10s), Reddit's 65s rate-limit `_sleep()`, or waiting on `updates.get()` in [delegate.py](file:///Users/krish/Developer/LLM/src/llm/delegate.py#L164), cancellation waits for the blocking operation, and closing `delegate.run_all` (`pool.shutdown(wait=False)`) leaves worker threads finishing API requests in the background.

---

## 5. Core Engine, Tools, Repair, Ledger, and Registry

### `src/llm/chat.py`

> All of these should be fixed

1. **Model ignoring `tool_choice="none"` leaves turn without an assistant answer.**
   At [chat.py](file:///Users/krish/Developer/LLM/src/llm/chat.py#L392-L398), if `left <= 0` and the model still emits tool calls on the `final=True` round, `_turn` appends `"not run"` tool messages, notices `"stopped: ..."`, and returns immediately—leaving `messages[-1].role == "tool"`, returning `""` from `send()`, and breaking the depth spec's anti-goal (_"A turn that ends without an answer"_).
2. **`stream()` skips `last_events.update(self.tools.events)` on early close or exception.**
   [chat.py](file:///Users/krish/Developer/LLM/src/llm/chat.py#L353-L355) updates `last_events` only after `yield from self._turn()` finishes normally, not in a `finally:` block.
3. **Budget & failure accounting inflates counts for unrun calls.**
   In [\_run_tools](file:///Users/krish/Developer/LLM/src/llm/chat.py#L522-L551), calls past `budget` get `"Error: not run, because this turn's tool budget is used up."`, and `_answer()` increments both `last_events["calls"]` and `last_events["failed"]` (because the string starts with `"Error:"`), even though those calls never ran.
4. **Usage tracking misses providers requiring `stream_options` and double-counts repeated chunk usage.**
   [\_create](file:///Users/krish/Developer/LLM/src/llm/chat.py#L489-L495) does not pass `stream_options={"include_usage": True}`, so OpenAI and strict OpenAI-compatible servers return `usage=None` on every chunk. Conversely, [\_accumulate_usage](file:///Users/krish/Developer/LLM/src/llm/chat.py#L497-L503) sums `usage` on _every_ chunk that carries it, which overcounts if a provider emits cumulative `usage` on multiple chunks within one round.
5. **`_collect_tool_calls` merges multiple tool calls when `fragment.index` is `None`.**
   [chat.py](file:///Users/krish/Developer/LLM/src/llm/chat.py#L636-L638) uses `getattr(fragment, "index", 0) or 0`; providers that omit `index` on parallel tool calls collide into slot `0`.
6. **Live-streamed leaked tool calls stay in live UI/terminal output.**
   Because `_round` yields `Delta("text", ...)` immediately before `_recover()` strips the call text ([chat.py](file:///Users/krish/Developer/LLM/src/llm/chat.py#L422-L428)) or `CORRECTION` pops the assistant message ([chat.py](file:///Users/krish/Developer/LLM/src/llm/chat.py#L381)), the user sees raw JSON or `<|tool_call_begin|>` tokens streamed live even though history omits them.
7. **`payload()` defaults `turn` to `0` instead of `-1`.**
   [chat.py](file:///Users/krish/Developer/LLM/src/llm/chat.py#L313-L320): if a synthetic message list has no `user` message, `i > 0` skips message `0`.

### `src/llm/tools.py`

8. **`HOST_BLOCK_LIMIT` blocks reads from pages already cached in `Pages`.**
   In [\_dispatch](file:///Users/krish/Developer/LLM/src/llm/tools.py#L277-L283), if `example.com` blocks two later URLs, `fetch_url(offset=...)` or `find_in_page` on a page _already downloaded and cached_ in `Pages` is refused even though it requires zero network requests.
    > Should be fixed
9. **Reddit `GIVE_UP` failures never trigger `HOST_BLOCK_LIMIT`.**
   `reddit.py` raises `web.WebError` (not `FetchError(kind="blocked")`), so [\_dispatch](file:///Users/krish/Developer/LLM/src/llm/tools.py#L294) never records Reddit blocks, and `reddit.com` / `old.reddit.com` / `redd.it` are tracked as separate hosts anyway.
    > Should be fixed.
10. **Weak deduplication keys in `_call_key` and `_normalized`.**
    - [tools.py](file:///Users/krish/Developer/LLM/src/llm/tools.py#L323-L343): `fetch_url(url="https://x.com")` and `fetch_url(url="https://x.com", offset=0)` produce different keys because default parameters aren't included.
    - URLs keep scheme/host case (`https://Example.com` ≠ `https://example.com`) in both `_normalized` and [web.py](file:///Users/krish/Developer/LLM/src/llm/web.py#L357).
    - List values (e.g. `record(items=[...])`) are not normalized recursively.
        > This one I did notice myself, but I could not think of a better way to do this. Any ideas?
11. **Concurrent `_dispatch` race on `seen` and `blocks`.**
    [tools.py](file:///Users/krish/Developer/LLM/src/llm/tools.py#L271-L296) releases `_memory.lock` during `_run()`, so two parallel sub-agents calling the same new URL both execute it and overwrite `seen[key]`.
    > Should be fixed
12. **Unvalidated argument types inside built-in tool functions.**
    If a model passes `count="5"` to `web_search` or `offset="100"` / `offset=True` to `fetch_url` ([tools.py](file:///Users/krish/Developer/LLM/src/llm/tools.py#L345-L380)), `min("5", 10)` or `max(0, "100")` raises `TypeError` (or accepts `True` as `1`), instead of coercing/validating explicitly with `ToolInputError`.
    > Should be fixed
13. **`record` resets the search-without-reading streak.**
    [tools.py](file:///Users/krish/Developer/LLM/src/llm/tools.py#L56-L240): alternating `web_search` and `record` resets `_searches` to `0`, letting a model loop on searches without ever opening a page.
    > Should be fixed
14. **`Tool.usage()` example fallback for array/object schemas.**
    [\_example](file:///Users/krish/Developer/LLM/src/llm/tools.py#L100-L110) returns `"text"` for `"array"` and `"object"` types, producing invalid examples for tools whose required parameter isn't scalar.
    > Should be fixed

### `src/llm/repair.py`

> All of these should be fixed

15. **Greedy `.*` in `_trailing`'s `name({...})` regex.**
    [repair.py](file:///Users/krish/Developer/LLM/src/llm/repair.py#L186-L188) uses `r"(?:^|\n)[ \t]*([\w.-]+)\((\{.*\})\)*\Z"` with `re.DOTALL`. If two `fn({...})` expressions appear in one message, `\{.*\}` spans from the first `{` to the last `}` and breaks parsing.
16. **`ast.literal_eval` fallback can return non-JSON-serializable dicts.**
    [repair.py](file:///Users/krish/Developer/LLM/src/llm/repair.py#L98-L99) allows Python literals like sets `{1, 2}`, bytes, complex numbers, or non-string keys `{1: "a"}`, which later crash `json.dumps` in `_call` or SDK request serialization.
17. **Double-encoded fenced strings and bare trailing repaired JSON not handled.**
    - Line 78 checks `value.strip().startswith("{")` before recursing, missing double-encoded strings wrapped in a markdown fence.
    - Line 178 uses `JSONDecoder().raw_decode()` on bare trailing JSON, so unlike fenced JSON, bare trailing JSON with trailing commas or single quotes is not repaired.
18. **`canonical_name` hyphen asymmetry.**
    [repair.py](file:///Users/krish/Developer/LLM/src/llm/repair.py#L108-L111) normalizes `-` to `_` on `name` but compares against `known.lower()` without `.replace("-", "_")`, and removes `_NAME_PREFIXES` only in fixed tuple order.

### `src/llm/ledger.py`

> All of these should be fixed

19. **Type coercion, empty-string handling, and formatting quirks in `Ledger.apply`.**
    - [ledger.py](file:///Users/krish/Developer/LLM/src/llm/ledger.py#L143-L145): `status = _status(args["status"]) if args.get("status") else None` ignores `status=""` instead of rejecting it; `finding` and `source` silently `str(...)` dicts/lists/bools.
    - Line 154: calling `record(items=["Via Carota"])` when `"Via Carota"` already exists returns `"Recorded: added 0 to do."`.
    - Lines 84–86 & 160–161: calling `record(item="X", source="https://...")` with no `finding` renders `"  -  (https://...)"` (blank bullet with extra space).
    - Lines 172–173: `render(compact=True)` only compacts `done` and `dead_end` items, leaving `in_progress` items and total length unbounded past `NOTES_CHARS`.
    - Line 210: `_from_report` grabs only the first `\n\n`-delimited paragraph; if a sub-agent opens with a short header (`Summary:\n\n...`), only the header enters the parent's notes.

### `src/llm/delegate.py`

20. **Minor roughness in `delegate.py`.**
    - [\_label](file:///Users/krish/Developer/LLM/src/llm/delegate.py#L284-L287) re-parses `call.arguments` instead of using the already-parsed `(task, item)`.
    - Lines 141 and 148 emit raw `tool_result` text without the `[label]` prefix used at line 172.
        > Should be fixed

### `src/llm/registry.py`

21. **`MissingAPIKeyError` falsely tells users `.env` works.**
    [registry.py](file:///Users/krish/Developer/LLM/src/llm/registry.py#L99-L100) says `"set {self.env_var} in your environment (or in .env)."` while [README.md](file:///Users/krish/Developer/LLM/README.md#L57) explicitly states `llm` does **not** read `.env` files.
    > Should be fixed
22. **Weak TOML validation & silent config failure.**
    - [registry.py](file:///Users/krish/Developer/LLM/src/llm/registry.py#L301-L311): non-string `default_model` or `aliases` values (e.g. integers/tables) are silently coerced with `str(...)`.
    - Line 442: `dict(pick("headers", ...))` raises a raw `ValueError` instead of `LLMError` if `headers` is a string or list in TOML.
    - Line 396: if `$LLM_CONFIG` points to a nonexistent path (e.g. typo), `_read_config` silently returns `{}` without error or warning.
    - Lines 341–345: alias cycles (`a = "b"`, `b = "a"`) fall through to `UnknownModelError("cannot tell which provider serves 'a'")` instead of reporting a cycle.
    - Line 447: `reasoning_replay` cannot be set in `config.toml` for custom providers or models accessed via aggregators like `openrouter` (e.g. `openrouter/moonshotai/kimi-k3`).
        > What's your suggestion for how to improve this? Is `tombi` useful for this? Some other TOML validation tool?

---

## 6. Web Fetching, Search Backends, Reddit, and Model Catalog

> All of these should be fixed

### `src/llm/web.py`

1. **Binary / non-text `Content-Type` payloads fed to the model as text.**
   [live_read](file:///Users/krish/Developer/LLM/src/llm/web.py#L322-L333) checks only `"html" in content_type.lower()` and otherwise sends `response.text`. Fetching a PDF (`application/pdf`) or image/binary from a search result feeds megabytes of decoded binary garbage to the LLM.
2. **`html_to_text` drops `<a href>` link targets and destroys `<pre>` whitespace.**
   [\_TextExtractor](file:///Users/krish/Developer/LLM/src/llm/web.py#L745-L775) discards link URLs (preventing a research turn from following `/menu` links listed on a homepage) and runs `_collapse()` on every line, stripping indentation from `<pre>` code blocks.
3. **Search backends crash on JSON `null` fields or malformed 200 responses.**
   [live_search](file:///Users/krish/Developer/LLM/src/llm/web.py#L274-L278) catches only `httpx.HTTPError`. A 200 OK HTML error/login page or unexpected JSON shape crashes `response.json()` (`ValueError`), and `_brave` / `_tavily` / `_exa` / `_searxng` ([web.py](file:///Users/krish/Developer/LLM/src/llm/web.py#L658-L708)) use `item.get("description", "")` / `item.get("content", "")` / `item.get("text", "")`, which return `None` when the key is JSON `null` and crash `html_to_text(None)`.
4. **DuckDuckGo Lite parser drops non-`http` redirect URLs and ignores `count`.**
   [\_DuckDuckGoParser](file:///Users/krish/Developer/LLM/src/llm/web.py#L814-L821) filters `if url.startswith("http")`, which discards `/l/?uddg=...` or `//duckduckgo.com/l/?...` redirect hrefs if DDG Lite returns them, and `_duckduckgo` ignores `_count` ([web.py](file:///Users/krish/Developer/LLM/src/llm/web.py#L713)).
5. **Minor `web.py` edge cases.**
    - [get_guarded](file:///Users/krish/Developer/LLM/src/llm/web.py#L568-L577): a 3xx redirect without a `Location` header breaks out of the loop and raises `"too many redirects"`.
    - [window](file:///Users/krish/Developer/LLM/src/llm/web.py#L378-L396): negative `offset` is silently clamped to `0` (`start = max(0, offset)`), and the footer hardcodes tool name `fetch_url`.
    - [find_passages](file:///Users/krish/Developer/LLM/src/llm/web.py#L433-L437): punctuation-only queries like `"---"` fall back to `phrase.split()` instead of raising `"find_in_page needs some words to look for"`.
    - Search and fetch helpers create a fresh `httpx.Client` per call rather than reusing connections.

### `src/llm/reddit.py`

6. **External links in Redlib listings are prefixed with `https://www.reddit.com`.**
   In [\_RedlibParser](file:///Users/krish/Developer/LLM/src/llm/reddit.py#L407-L408), `owner.url = _SITE + (values.get("href") or "")` turns an external link post's `https://example.com/...` into `https://www.reddit.comhttps://example.com/...`. `urllib.parse.urljoin(_SITE, href)` avoids this.
7. **20-second Redlib request timeout triggers a redundant 20-second retry before falling back.**
   [\_try_redlib](file:///Users/krish/Developer/LLM/src/llm/reddit.py#L172-L177) catches all `httpx.TransportError` (including `TimeoutException`) and returns `None`. When Redlib is up but slow to fetch Reddit, `_start_redlib` probes `/` (succeeds in <1s), returns `None`, and [read](file:///Users/krish/Developer/LLM/src/llm/reddit.py#L140-L154) makes a second 20s request before reporting Redlib unreachable and falling back to RSS.
8. **Empty feed/Redlib responses skip `live_read`'s empty-page check, and feed rate-limit sleep is uninterruptible.**
    - [web.py](file:///Users/krish/Developer/LLM/src/llm/web.py#L312-L313) returns `reddit.read(url)` before checking `if not text:`. An empty feed/listing returns `""` instead of raising an error.
    - [\_via_feed](file:///Users/krish/Developer/LLM/src/llm/reddit.py#L545) sleeps up to 65 seconds (`FEED_MAX_WAIT`) in blocking `_sleep()`.
    - `_answering()` and `_via_redlib()` use `httpx` with default `trust_env=True`, so `HTTP_PROXY` can break loopback Redlib connections; `_launched` tracks processes globally without keying by `base` URL.

### `src/llm/catalog.py`

9. **Non-atomic cache writes and no negative caching.**
   [\_write_cache](file:///Users/krish/Developer/LLM/src/llm/catalog.py#L111-L117) overwrites `<provider>.json` directly instead of writing a temp file and renaming, and skips caching when `models` is empty `[]` (so providers with empty/missing `/models` like Perplexity are re-queried on every picker visit).

---

## 7. CLI, REPL, and Picker (`cli.py`, `repl.py`, `ui.py`)

> All of these should in principle be fixed, but these are lower priority because I only rarely use the CLI/REPL/Picker. I almost exclusively use the GUI.

### `src/llm/cli.py`

1. **Bad `config.toml` dumps raw tracebacks on almost all commands.**
   `Registry.load()` is wrapped in `try...except LLMError` only in `gui` ([cli.py](file:///Users/krish/Developer/LLM/src/llm/cli.py#L171-L174)), not in `chat`, `ask`, `models`, `providers`, `resolve`, or `eval_`.
2. **`llm ask --markdown` discards tool and harness notices.**
   [cli.py](file:///Users/krish/Developer/LLM/src/llm/cli.py#L125-L130) calls `session.send(full)`, suppressing `tool_call` and `notice` deltas that `--stream` writes to `stderr` (contrary to [README.md](file:///Users/krish/Developer/LLM/README.md#L113)). Also `ask` has no `--no-reasoning` flag, and `_die()` prints errors to `stdout` (`ui.console`) instead of `ui.stderr`.
3. **Unvalidated CLI numeric options.**
    - `gui` `--port` ([cli.py](file:///Users/krish/Developer/LLM/src/llm/cli.py#L163)) has no `min=1, max=65535`: `--port 0` binds an ephemeral port in `_ensure_free`, then prints `http://127.0.0.1:0/?token=...`; `--port 99999` raises `OverflowError`.
    - `fetch` `--chars 0` ([cli.py](file:///Users/krish/Developer/LLM/src/llm/cli.py#L287)) silently falls back to `page_chars(url)` via `chars or ...`; negative `--chars` slices unexpectedly.

### `src/llm/repl.py`

4. **In-chat commands crash the REPL on bad inputs or Rich markup.**
    - [\_run_command](file:///Users/krish/Developer/LLM/src/llm/repl.py#L278-L284) has no error boundary: `/model bad`, `/save /bad/dir/x.md`, etc. raise `LLMError` or `OSError` and kill the REPL.
    - `_cmd_history` ([repl.py](file:///Users/krish/Developer/LLM/src/llm/repl.py#L184-L187)) prints `{message.content}` without `markup=False` (crashing with `MarkupError` or eating `[1]`-style text in answers/notes) and hides `tool_calls`. `_cmd_system` ([repl.py](file:///Users/krish/Developer/LLM/src/llm/repl.py#L173)) also omits `markup=False`.
5. **REPL command UX inconsistencies.**
    - `_cmd_temp` ([repl.py](file:///Users/krish/Developer/LLM/src/llm/repl.py#L201-L207)) accepts `nan` and `inf`, has no way to view or clear the current temperature (unlike `/system` and `/depth`).
    - `_cmd_web` ([repl.py](file:///Users/krish/Developer/LLM/src/llm/repl.py#L220)) replaces `session.tools` with a fresh `web_toolbox()` every toggle, discarding the conversation's cached `Pages` and blocked-host `_Memory` (unlike GUI `apply_settings`, though toggling off clears it there too).
    - `_banner` ([repl.py](file:///Users/krish/Developer/LLM/src/llm/repl.py#L317-L327)) omits active research depth when `--web` is on.
    - `_prompt_session` ([repl.py](file:///Users/krish/Developer/LLM/src/llm/repl.py#L294-L299)) types `event: object` with `# ty: ignore[missing-attribute]` instead of `KeyPressEvent`.

### `src/llm/ui.py`

6. **Free-text fallback after picking a provider mangles aliases and bare IDs.**
   In [\_pick_from_provider](file:///Users/krish/Developer/LLM/src/llm/ui.py#L114-L119), when a provider returns no models, `_ask_free_text()` prompts for _"Model id (alias, 'provider/model', or a known id):"_, and [pick_model](file:///Users/krish/Developer/LLM/src/llm/ui.py#L73) unconditionally prepends `f"{picked.name}/"` if there is no `/`, turning an alias like `kimi` into e.g. `perplexity/kimi`.
7. **`_select` fallback drops `use_shortcuts=False`.**
   [ui.py](file:///Users/krish/Developer/LLM/src/llm/ui.py#L147-L148) omits `use_shortcuts` in the `except TypeError:` branch.

---

## 8. Chat GUI Backend & Frontend

### Backend (`src/llm/gui/`)

> Should be fixed

1. **`NaN` / `Infinity` temperature corrupts chat JSON for browsers.**
   `SettingsBody.temperature` ([app.py](file:///Users/krish/Developer/LLM/src/llm/gui/app.py#L48)) is not checked for `math.isfinite`, and `_line()` ([store.py](file:///Users/krish/Developer/LLM/src/llm/gui/store.py#L178)) uses `json.dumps(..., allow_nan=True)` by default—writing bare `NaN` that breaks `JSON.parse()` on `/api/chats/{id}`.
2. **`BalanceMeter` disk & reload inefficiencies.**
    - [meter.py](file:///Users/krish/Developer/LLM/src/llm/gui/meter.py#L111) writes `meter.json` non-atomically.
    - [app.py](file:///Users/krish/Developer/LLM/src/llm/gui/app.py#L287) re-parses the entire chat `.jsonl` on every 15s `/cost` poll just to read `.spent`.
3. **Chat JSONL load edge cases in `store.py`.**
    - [\_parse](file:///Users/krish/Developer/LLM/src/llm/gui/store.py#L300-L314): a leading blank line on line 0 (`number == 0`) or a damaged initial `settings` line on line 1 causes the entire chat to return `None` and vanish from the sidebar.
    - [\_without_dangling_tool_calls](file:///Users/krish/Developer/LLM/src/llm/gui/store.py#L346-L368): on an ungraceful crash mid-tool-run, dropping the dangling assistant message also drops any `content` and `reasoning` that arrived before the tool calls.
    - [create](file:///Users/krish/Developer/LLM/src/llm/gui/store.py#L90-L92): 24-bit random suffix with `"x"` mode doesn't retry on collision.
4. **Startup & shutdown roughness in `launch.py` and `runs.py`.**
    - [launch.py](file:///Users/krish/Developer/LLM/src/llm/gui/launch.py#L68): `Registry.load()` runs twice (in `cli.py` and again in `app_factory`).
    - [runs.py](file:///Users/krish/Developer/LLM/src/llm/gui/runs.py#L260-L263): `RunManager.adopt()` mutates `run.owner` outside `self._lock`.
    - `ChatRun` only persists `Message`s, so live `notice` (`harness: ...`), `usage`, and `error` events disappear when switching chats or reloading.

### Frontend (`src/llm/gui/static/`)

5. **Settings dialog corrupts aliases and bare model IDs.**
   In [app.js](file:///Users/krish/Developer/LLM/src/llm/gui/static/app.js#L776-L826), `openSettings()` splits `settings.model` on `"/"`. If `default_model` or `llm gui -m` is an alias (`"kimi"`) or prefix-resolved ID (`"kimi-k3"`), `known` is `false`, so it defaults the provider dropdown to the first ready provider (say `anthropic`). Clicking Save (even just to edit system prompt or temperature) prepends that wrong provider (`anthropic/kimi-k3`).
    > Should be fixed
6. **Settings dialog rejects fine-grained temperatures and blocks typed models.**
    - [index.html](file:///Users/krish/Developer/LLM/src/llm/gui/static/index.html#L81) uses `step="0.1"` on `#set-temperature`, so native HTML5 form validation blocks valid temperatures like `0.15` or `0.25`. Use `step="any"`.
    - [app.js](file:///Users/krish/Developer/LLM/src/llm/gui/static/app.js#L812-L821) hides `#set-model-typed` whenever `/models` returns any items, making it impossible to type an unlisted model or an alias, and provides no filter for huge lists (e.g. OpenRouter).
        > Should be fixed
7. **Parallel sub-agents corrupt live tool call / result pairing.**
   [app.js](file:///Users/krish/Developer/LLM/src/llm/gui/static/app.js#L300-L316) stores only a single `this.tool` reference on `Turn`. When multiple `delegate` calls run in one round—and emit `[item] subtool(...)` `tool_call` deltas without individual `tool_result`s—every `tool_call` overwrites `this.tool`, attaching the first sub-agent's final report to another sub-agent's last sub-tool row and dropping subsequent reports.
    > Should be fixed
8. **Other live rendering & navigation bugs in `app.js`.**
    - `openChat(id)` ([app.js](file:///Users/krish/Developer/LLM/src/llm/gui/static/app.js#L458-L488)) has no stale-response check: clicking Chat A then quickly Chat B lets a slower Chat A response overwrite Chat B. There is also a tiny race window when opening a chat right after `runs.start` before the worker thread appends the new `user` message to disk.
    - `closeThinking()` ([app.js](file:///Users/krish/Developer/LLM/src/llm/gui/static/app.js#L268-L275)) uses `performance.now() - think.started` (wrong on `/attach` replay) and outputs `"Thinking · "` with a trailing middot when `seconds(took)` returns `""` for `0`.
    - `Turn.text()` ([app.js](file:///Users/krish/Developer/LLM/src/llm/gui/static/app.js#L285-L291)) doesn't cancel a pending `requestAnimationFrame` in `closeAnswer()`, causing redundant DOM replacement.
    - Recovered or corrected tool-call text streamed during `_round` remains visible in the live `.answer` div until the chat is reloaded.
    - `money()` ([app.js](file:///Users/krish/Developer/LLM/src/llm/gui/static/app.js#L730-L733)) formats negative numbers as `$-1.5000` instead of `-$1.5000`.
    - `readEvents()` ([app.js](file:///Users/krish/Developer/LLM/src/llm/gui/static/app.js#L388-L397)) ignores trailing buffered data if a stream closes without `\n\n`.
        > Should be fixed
9. **Accessibility & narrow-viewport layout gaps.**
    - [app.js](file:///Users/krish/Developer/LLM/src/llm/gui/static/app.js#L604-L619): sidebar `.chat-item` entries are clickable `<div>`s (not `<button>`/`<a>`, no `tabindex` or keyboard handler), and [style.css](file:///Users/krish/Developer/LLM/src/llm/gui/static/style.css#L515-L529) sets `visibility: hidden` on `.del` until `:hover`, removing delete buttons from the Tab order entirely.
        > Should be fixed
    - [style.css](file:///Users/krish/Developer/LLM/src/llm/gui/static/style.css#L1196-L1224) keeps the sidebar fixed at `168px` even on small screens with no toggle, while hiding `.cost` and `.hint`.
        > I am not too concerned about this, I only use the GUI on my laptop.
    - [index.html](file:///Users/krish/Developer/LLM/src/llm/gui/static/index.html#L57) omits `Alt+Enter` from the hint even though [app.js](file:///Users/krish/Developer/LLM/src/llm/gui/static/app.js#L874) binds it.
        > Should be fixed

---

## 9. Evals (`src/llm/evals/`)

> All of these should be fixed

1. **`--budget 0` silently ignored and `load_suite` validation gaps.**
    - [runner.py](file:///Users/krish/Developer/LLM/src/llm/evals/runner.py#L194): `if budget:` treats `0` as falsy and falls back to the depth's budget (should be `if budget is not None:` plus CLI `min=1`).
    - [runner.py](file:///Users/krish/Developer/LLM/src/llm/evals/runner.py#L129-L146): doesn't verify `data.get("task")` is a `list` or check for duplicate task IDs; `score()` deduplicates `missed` by `check.name` (masking duplicate check names).
2. **Eval tables omit error text and total sub-agent counts.**
   [runner.py](file:///Users/krish/Developer/LLM/src/llm/evals/runner.py#L280-L339): `detail` shows `"error"` under `cover` without surfacing `run.error` anywhere in either table, and `totals` omits sub-agent counts.
3. **Weak checks in `research.toml`.**
    - [research.toml](file:///Users/krish/Developer/LLM/src/llm/evals/research.toml#L125-L147) (`re-flags`): prompt asks for full name, short name, _and_ inline letter, yet `verbose's inline letter` (`['\(\?x\)', 're\.X\b']`) and `DOTALL's inline letter` (`['\(\?s\)', 're\.S\b']`) award 100% if either the short name _or_ the inline letter appears.
    - [research.toml](file:///Users/krish/Developer/LLM/src/llm/evals/research.toml#L50-L75) (`package-licenses`): never checks the prompt's second question (_"say which of them are not under the MIT license"_), and single-line regexes (`[^\n]{0,60}`) break if a model formats answers across lines.
4. **Corrupt cassette JSON crashes instead of raising `SuiteError`.**
   [cassette.py](file:///Users/krish/Developer/LLM/src/llm/evals/cassette.py#L47) calls `json.loads` unhandled, and line 67 doesn't lowercase scheme/host in cache keys.

---

## 10. Test Coverage Gaps

- **Zero unit tests** for [catalog.py](file:///Users/krish/Developer/LLM/src/llm/catalog.py) (`_fetch`, `_normalise`, cache TTL/corruption, `clear_cache`) and [ui.py](file:///Users/krish/Developer/LLM/src/llm/ui.py) (`pick_model`, `providers_table`, `search_table`, `search_status`).
    > Should be fixed
- **Minimal CLI test coverage:** [test_cli.py](file:///Users/krish/Developer/LLM/tests/test_cli.py) only tests `ask --depth`; `chat`, `ask` (stdin piping, `--markdown`, error exit), `models`, `providers`, `resolve`, `web`, `fetch`, `init`, and `clear-cache` have no CLI tests.
    > This is a byproduct of the fact that I only rarely use the CLI, so I haven't devoted much effort to writing tests for it.
- **No automated frontend / browser tests** (DOM behavior, SSE parsing, settings dialog, sanitization) beyond syntax checking and manual inspection.
    > How do you suggest we test the frontend/browser? Through `selenium`? I have `safaridriver` enabled on this computer. We could use `playwright`, but that would be limited to Chromium based browsers, whereas I primarily use Safari.
- **Missing real-streaming test for `MAX_BYTES`:** [test_web.py](file:///Users/krish/Developer/LLM/tests/test_web.py#L169-L179) only tests `Content-Length` header rejection on a 1-byte body, missing chunked oversized streams.
    > Should be fixed

---

## 11. Documentation Drift & Contradictions

> All of these should be fixed

1. **`.env` support contradiction:** [README.md](file:///Users/krish/Developer/LLM/README.md#L57) says `llm` does not read `.env` files, while [registry.py](file:///Users/krish/Developer/LLM/src/llm/registry.py#L99-L100) tells users to set keys `(or in .env)` (and [.vscode/settings.json](file:///Users/krish/Developer/LLM/.vscode/settings.json#L3) enables `.env` in VS Code terminals).
    > It's totally fine to read `.env` files.
2. **"No model ids are hardcoded" vs `registry.py`:** [README.md](file:///Users/krish/Developer/LLM/README.md#L134) claims no model IDs are hardcoded, while [registry.py](file:///Users/krish/Developer/LLM/src/llm/registry.py#L157-L161) hardcodes `kimi-k3`, `kimi-k2.7-code`, and prefix hints.
3. **`ask` stderr claim:** [README.md](file:///Users/krish/Developer/LLM/README.md#L113) states notices go to stderr for `ask`, which is false under `--markdown`.
4. **Incomplete config / files / REPL docs:**
    - [README.md](file:///Users/krish/Developer/LLM/README.md#L296-L309) omits `fallback_key` in the `[providers.*]` example.
    - [README.md](file:///Users/krish/Developer/LLM/README.md#L337-L347) Files table omits `meter.json` (`$XDG_DATA_HOME/llm/chats/meter.json`) and default paths for `evals`.
    - [README.md](file:///Users/krish/Developer/LLM/README.md#L146-L158) and `_HELP` in [repl.py](file:///Users/krish/Developer/LLM/src/llm/repl.py#L262-L274) omit supported aliases `/m`, `/quit`, `/?`.
5. **Stale Redlib link & design specs:**
    - [docs/web-access.md](file:///Users/krish/Developer/LLM/docs/web-access.md#L85) links to the unmaintained `redlib-org/redlib` repository in the main Reddit intro before mentioning Nachtalb's fork later.
    - [docs/superpowers/specs/2026-10-18-chat-gui-design.md](file:///Users/krish/Developer/LLM/docs/superpowers/specs/2026-10-18-chat-gui-design.md#L53-L76) still references lowering to Python `>=3.14` and lists code-copy buttons as a non-goal (now implemented in [app.js](file:///Users/krish/Developer/LLM/src/llm/gui/static/app.js#L93-L99)).
